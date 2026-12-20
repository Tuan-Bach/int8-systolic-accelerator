"""
Download pretrained ViT-Base/16 fine-tuned on CIFAR-10 (97.88% reported test acc),
quantize all 73 Transformer Linear GEMM layers to symmetric INT8 (matching our
8x8 INT8 systolic array MAC + post_proc requantizer), evaluate FP32 vs INT8
accuracy on CIFAR-10 test images, and export real hex vectors for Verilator RTL.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T
from huggingface_hub import hf_hub_download

REPO_ID = "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10"
ROOT = Path(__file__).resolve().parent.parent
VEC_DIR = ROOT / "sim" / "vectors"
DATA_DIR = ROOT / "sim" / "data"


def choose_mult_shift(real_scale: float) -> tuple[int, int]:
    """Convert float scale to hardware (mult: uint16, shift: uint5) for rtl/post_proc.sv."""
    if real_scale <= 0:
        return 0, 15
    for s in range(30, -1, -1):
        m = int(round(real_scale * (1 << s)))
        if 1 <= m <= 65535:
            return m, s
    return 1, 0


def hw_post_proc(acc_int32: np.ndarray, requant_en: bool, relu_en: bool, mult: int, shift: int) -> np.ndarray:
    """Bit-exact Python model of rtl/post_proc.sv."""
    val = acc_int32.astype(np.int64)
    if relu_en:
        val = np.maximum(val, 0)
    if not requant_en:
        return val.astype(np.int32)
    scaled = val * int(mult)
    if shift > 0:
        scaled = (scaled + (1 << (shift - 1))) >> shift
    return np.clip(scaled, -128, 127).astype(np.int8)


def pack_int8_word(vec: np.ndarray) -> str:
    word = 0
    for idx, val in enumerate(vec):
        word |= (int(val) & 0xFF) << (8 * idx)
    return f"{word:0{len(vec) * 2}x}"


def write_mat_a(path: Path, A: np.ndarray) -> None:
    with path.open("w") as f:
        for k in range(A.shape[1]):
            f.write(pack_int8_word(A[:, k]) + "\n")


def write_mat_b(path: Path, B: np.ndarray) -> None:
    with path.open("w") as f:
        for k in range(B.shape[0]):
            f.write(pack_int8_word(B[k, :]) + "\n")


def write_mat_c(path: Path, C: np.ndarray) -> None:
    with path.open("w") as f:
        for val in C.flatten():
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")


class ViTSelfAttention(nn.Module):
    def __init__(self, hidden=768, heads=12):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)

    def forward(self, x):
        B, S, D = x.shape
        q = self.query(x).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        return attn.transpose(1, 2).contiguous().view(B, S, D)


class ViTLayer(nn.Module):
    def __init__(self, hidden=768, heads=12, mlp=3072, eps=1e-12):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(hidden, eps=eps)
        self.attention = nn.Module()
        self.attention.attention = ViTSelfAttention(hidden, heads)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(hidden, hidden)
        self.layernorm_after = nn.LayerNorm(hidden, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(hidden, mlp)
        self.output = nn.Module()
        self.output.dense = nn.Linear(mlp, hidden)

    def forward(self, x):
        h = self.attention.attention(self.layernorm_before(x))
        x = x + self.attention.output.dense(h)
        m = F.gelu(self.intermediate.dense(self.layernorm_after(x)))
        x = x + self.output.dense(m)
        return x


class ViTForCIFAR10(nn.Module):
    """Exact HuggingFace ViTForImageClassification architecture (zero extra deps)."""
    def __init__(self, hidden=768, layers=12, heads=12, mlp=3072, num_classes=10, eps=1e-12):
        super().__init__()
        self.vit = nn.Module()
        self.vit.embeddings = nn.Module()
        self.vit.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.vit.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, 197, hidden))
        self.vit.embeddings.patch_embeddings = nn.Module()
        self.vit.embeddings.patch_embeddings.projection = nn.Conv2d(3, hidden, kernel_size=16, stride=16)
        self.vit.encoder = nn.Module()
        self.vit.encoder.layer = nn.ModuleList([ViTLayer(hidden, heads, mlp, eps) for _ in range(layers)])
        self.vit.layernorm = nn.LayerNorm(hidden, eps=eps)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x):
        B = x.shape[0]
        p = self.vit.embeddings.patch_embeddings.projection(x).flatten(2).transpose(1, 2)
        cls = self.vit.embeddings.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, p], dim=1) + self.vit.embeddings.position_embeddings
        for blk in self.vit.encoder.layer:
            h = blk(h)
        h = self.vit.layernorm(h)
        return self.classifier(h[:, 0])


class Int8Linear(nn.Module):
    """Symmetric per-channel INT8 weight + dynamic per-token INT8 activation GEMM."""
    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.detach()
        w_scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        self.register_buffer("w_scale", w_scale.squeeze(1))
        self.register_buffer("w_q", torch.clamp(torch.round(w / w_scale), -128, 127))
        self.register_buffer("bias", lin.bias.detach().clone() if lin.bias is not None else None)

    def forward(self, x):
        # Dynamic per-token symmetric INT8 activation quantization
        a_scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        x_q = torch.clamp(torch.round(x / a_scale), -128, 127)
        # Exact integer MAC (INT8 x INT8 -> INT32)
        y_int = F.linear(x_q, self.w_q, bias=None)
        y = y_int * (a_scale * self.w_scale)
        if self.bias is not None:
            y = y + self.bias
        return y


def quantize_linears_int8(module: nn.Module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8Linear(child))
            count += 1
        else:
            count += quantize_linears_int8(child)
    return count


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, label: str = "") -> tuple[float, int, int]:
    model.eval()
    correct, total = 0, 0
    t_start = time.time()
    next_log = 1000
    for imgs, labels in loader:
        logits = model(imgs)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
        if label and total >= next_log:
            print(f"  [{label}] {total} imgs | acc={100.0 * correct / total:.2f}% | elapsed={time.time() - t_start:.1f}s", flush=True)
            next_log += 1000
    return 100.0 * correct / total, correct, total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-n", type=int, default=500, help="Number of CIFAR-10 test images to evaluate (up to 10000)")
    parser.add_argument("--int8-only", action="store_true", help="Skip FP32 pass and use official 10k FP32 eval_results.json")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Downloading/loading weights from {REPO_ID}...", flush=True)
    ckpt_path = hf_hub_download(REPO_ID, "pytorch_model.bin")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    model_fp32 = ViTForCIFAR10()
    missing, unexpected = model_fp32.load_state_dict(state, strict=False)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"
    model_fp32.eval()

    model_int8 = copy.deepcopy(model_fp32)
    n_quant = quantize_linears_int8(model_int8)
    model_int8.eval()
    print(f"Loaded ViT-Base/16 cleanly. Quantized {n_quant} Linear GEMM layers to INT8.", flush=True)

    tf = T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test_ds = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=tf)

    eval_n = min(args.eval_n, len(test_ds))
    eval_loader = DataLoader(Subset(test_ds, range(eval_n)), batch_size=64, shuffle=False, num_workers=4)

    if args.int8_only:
        eval_json = json.loads(Path(hf_hub_download(REPO_ID, "eval_results.json")).read_text())
        fp32_acc = round(float(eval_json["eval_accuracy"]) * 100.0, 2)
        print(f"FP32 CIFAR-10 Baseline (official eval_results.json, N=10000): {fp32_acc:.2f}%", flush=True)
    else:
        t1 = time.time()
        fp32_acc, fp32_ok, _ = evaluate(model_fp32, eval_loader, "FP32")
        print(f"FP32 CIFAR-10 Accuracy (N={eval_n}): {fp32_acc:.2f}% ({fp32_ok}/{eval_n}) in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    int8_acc, int8_ok, _ = evaluate(model_int8, eval_loader, "INT8")
    print(f"INT8 CIFAR-10 Accuracy (N={eval_n}): {int8_acc:.2f}% ({int8_ok}/{eval_n}) in {time.time()-t2:.1f}s (drop: {fp32_acc - int8_acc:+.2f}%)", flush=True)

    # Export real quantized ViT-Base/16 GEMM tiles from real CIFAR-10 test images
    captured = {}
    def hook_fn(name):
        def _hook(mod, inp, out):
            if name not in captured:
                captured[name] = inp[0].detach()
        return _hook

    h1 = model_int8.vit.encoder.layer[0].intermediate.dense.register_forward_hook(hook_fn("mlp_fc1"))
    h2 = model_int8.classifier.register_forward_hook(hook_fn("classifier"))

    batch_imgs = torch.stack([test_ds[i][0] for i in range(8)])
    batch_labels = [test_ds[i][1] for i in range(8)]
    with torch.no_grad():
        batch_logits = model_int8(batch_imgs)
    h1.remove()
    h2.remove()

    VEC_DIR.mkdir(parents=True, exist_ok=True)

    # Tile 1: Real Transformer MLP FC1 layer (8 patch tokens x K=64 slice x 8 hidden units)
    mlp_mod = model_int8.vit.encoder.layer[0].intermediate.dense
    x_mlp = captured["mlp_fc1"][0, :8, :]  # (8 tokens, 768)
    a_scale = x_mlp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    A_mlp = torch.clamp(torch.round(x_mlp / a_scale), -128, 127)[:, :64].numpy().astype(np.int8)  # (8, 64)
    B_mlp = mlp_mod.w_q[:8, :64].T.numpy().astype(np.int8)                                       # (64, 8)
    C_mlp_i32 = A_mlp.astype(np.int32) @ B_mlp.astype(np.int32)
    mult_c, shift_c = choose_mult_shift(127.0 / max(float(np.max(np.maximum(C_mlp_i32, 0))), 1.0))
    C_mlp_i8 = hw_post_proc(C_mlp_i32, requant_en=True, relu_en=True, mult=mult_c, shift=shift_c)

    # Tile 2: Real Final Classifier Head (8 real CIFAR-10 test images x K=64 feature slice x 8 classes)
    cls_mod = model_int8.classifier
    x_cls = captured["classifier"]  # (8 images, 768)
    c_scale = x_cls.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    A_fc = torch.clamp(torch.round(x_cls / c_scale), -128, 127)[:, :64].numpy().astype(np.int8)  # (8, 64)
    B_fc = cls_mod.w_q[:8, :64].T.numpy().astype(np.int8)                                        # (64, 8)
    C_fc_i32 = A_fc.astype(np.int32) @ B_fc.astype(np.int32)
    mult_f, shift_f = choose_mult_shift(127.0 / max(float(np.max(np.abs(C_fc_i32))), 1.0))
    C_fc_i8 = hw_post_proc(C_fc_i32, requant_en=True, relu_en=False, mult=mult_f, shift=shift_f)

    write_mat_a(VEC_DIR / "cifar10_conv_a.hex", A_mlp)
    write_mat_b(VEC_DIR / "cifar10_conv_b.hex", B_mlp)
    write_mat_c(VEC_DIR / "cifar10_conv_c32.hex", C_mlp_i32)
    write_mat_c(VEC_DIR / "cifar10_conv_c8.hex", C_mlp_i8.astype(np.int32))

    write_mat_a(VEC_DIR / "cifar10_fc_a.hex", A_fc)
    write_mat_b(VEC_DIR / "cifar10_fc_b.hex", B_fc)
    write_mat_c(VEC_DIR / "cifar10_fc_c32.hex", C_fc_i32)
    write_mat_c(VEC_DIR / "cifar10_fc_c8.hex", C_fc_i8.astype(np.int32))

    with (VEC_DIR / "cifar10_cfg.hex").open("w") as f:
        f.write(f"{mult_c & 0xFFFFFFFF:08x}\n")
        f.write(f"{shift_c & 0xFFFFFFFF:08x}\n")
        f.write(f"{mult_f & 0xFFFFFFFF:08x}\n")
        f.write(f"{shift_f & 0xFFFFFFFF:08x}\n")

    metrics = {
        "dataset": "CIFAR-10",
        "model": "ViT-Base/16 (aaraki/vit-base-patch16-224-in21k-finetuned-cifar10)",
        "quantized_gemm_layers": n_quant,
        "eval_samples": eval_n,
        "fp32_acc": round(fp32_acc, 2),
        "int8_acc": round(int8_acc, 2),
        "acc_drop": round(fp32_acc - int8_acc, 2),
        "sample8_labels": batch_labels,
        "sample8_int8_preds": batch_logits.argmax(dim=1).tolist(),
        "mlp_tile_mult": mult_c,
        "mlp_tile_shift": shift_c,
        "fc_tile_mult": mult_f,
        "fc_tile_shift": shift_f,
    }
    with (ROOT / "sim" / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved sim/metrics.json and CIFAR-10 RTL hex vectors:")
    print(json.dumps(metrics, indent=2))
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
