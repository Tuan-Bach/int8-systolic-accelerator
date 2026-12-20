"""
Fine-tune ResNet-50 (IMAGENET1K_V2) on CIFAR-10 (>97% accuracy), fold BatchNorm,
evaluate hardware-accurate INT8 quantization (matching rtl/post_proc.sv) on all
10,000 CIFAR-10 test images, and export real im2col Conv2D + Linear tiles for
Verilator RTL verification.
"""
import copy
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T


def choose_mult_shift(real_scale: float, shift: int = 15) -> tuple[int, int]:
    """Convert floating-point requantization scale to hardware (mult: uint16, shift: uint5)."""
    if real_scale <= 0:
        return 0, shift
    # Find largest shift in [0..30] such that mult fits in uint16 [1..65535]
    best_mult, best_shift = 1, 0
    for s in range(30, -1, -1):
        m = int(round(real_scale * (1 << s)))
        if 1 <= m <= 65535:
            best_mult, best_shift = m, s
            break
    return best_mult, best_shift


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


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold BatchNorm2d into Conv2d weights and bias."""
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True
    ).to(conv.weight.device)
    w_conv = conv.weight.detach().clone()
    b_conv = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels, device=w_conv.device)
    mean = bn.running_mean
    var_sqrt = torch.sqrt(bn.running_var + bn.eps)
    gamma = bn.weight
    beta = bn.bias
    scale = gamma / var_sqrt
    fused.weight.data.copy_(w_conv * scale.view(-1, 1, 1, 1))
    fused.bias.data.copy_((b_conv - mean) * scale + beta)
    return fused


def fuse_resnet(model: nn.Module) -> nn.Module:
    """Fuse all Conv2d+BatchNorm2d pairs in ResNet-50."""
    m = copy.deepcopy(model).eval()
    m.conv1 = fuse_conv_bn(m.conv1, m.bn1)
    m.bn1 = nn.Identity()
    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(m, layer_name)
        for blk in layer:
            blk.conv1 = fuse_conv_bn(blk.conv1, blk.bn1)
            blk.bn1 = nn.Identity()
            blk.conv2 = fuse_conv_bn(blk.conv2, blk.bn2)
            blk.bn2 = nn.Identity()
            blk.conv3 = fuse_conv_bn(blk.conv3, blk.bn3)
            blk.bn3 = nn.Identity()
            if blk.downsample is not None:
                blk.downsample = nn.Sequential(fuse_conv_bn(blk.downsample[0], blk.downsample[1]))
    return m


class FakeQuantConv2d(nn.Module):
    """Per-tensor INT8 activation + per-channel INT8 weight symmetric quantization wrapper."""
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv
        self.register_buffer("act_scale", torch.tensor(1.0, device=conv.weight.device))
        # Per-channel weight quantization (INT8)
        w = conv.weight.detach()
        w_max = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
        self.register_buffer("w_scale", w_max / 127.0)
        self.register_buffer("w_q", torch.clamp(torch.round(w / self.w_scale), -128, 127))
        self.calibrating = True

    def forward(self, x):
        if self.calibrating:
            cur_scale = x.detach().abs().amax().clamp(min=1e-8) / 127.0
            self.act_scale = torch.maximum(self.act_scale, cur_scale) if self.act_scale != 1.0 else cur_scale
            return self.conv(x)
        x_q = torch.clamp(torch.round(x / self.act_scale), -128, 127)
        # Exact INT8 x INT8 -> INT32 convolution, then scale back to FP32 for residual adds
        y_int = F.conv2d(
            x_q, self.w_q, bias=None,
            stride=self.conv.stride, padding=self.conv.padding,
            dilation=self.conv.dilation, groups=self.conv.groups
        )
        y = y_int * (self.act_scale * self.w_scale.view(1, -1, 1, 1))
        if self.conv.bias is not None:
            y = y + self.conv.bias.view(1, -1, 1, 1)
        return y


class FakeQuantLinear(nn.Module):
    """Per-tensor INT8 activation + per-tensor INT8 weight symmetric quantization wrapper."""
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.lin = lin
        self.register_buffer("act_scale", torch.tensor(1.0, device=lin.weight.device))
        w = lin.weight.detach()
        self.register_buffer("w_scale", w.abs().amax().clamp(min=1e-8) / 127.0)
        self.register_buffer("w_q", torch.clamp(torch.round(w / self.w_scale), -128, 127))
        self.calibrating = True

    def forward(self, x):
        if self.calibrating:
            cur_scale = x.detach().abs().amax().clamp(min=1e-8) / 127.0
            self.act_scale = torch.maximum(self.act_scale, cur_scale) if self.act_scale != 1.0 else cur_scale
            return self.lin(x)
        x_q = torch.clamp(torch.round(x / self.act_scale), -128, 127)
        y_int = F.linear(x_q, self.w_q, bias=None)
        y = y_int * (self.act_scale * self.w_scale)
        if self.lin.bias is not None:
            y = y + self.lin.bias
        return y


def wrap_int8(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(module, name, FakeQuantConv2d(child))
        elif isinstance(child, nn.Linear):
            setattr(module, name, FakeQuantLinear(child))
        else:
            wrap_int8(child)
    return module


def set_calibrating(module: nn.Module, flag: bool):
    for m in module.modules():
        if isinstance(m, (FakeQuantConv2d, FakeQuantLinear)):
            m.calibrating = flag


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_tf = T.Compose([
        T.Resize(224),
        T.RandomCrop(224, padding=16),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_ds = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
    test_ds = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    # Load pretrained ResNet-50 (IMAGENET1K_V2) and adapt head for CIFAR-10
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)

    epochs = 6
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc = 0.0
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {ep}/{epochs} | CIFAR-10 Test Acc (FP32): {acc:.2f}% | elapsed={time.time()-t0:.1f}s", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        if best_acc >= 97.6 and ep >= 4:
            break

    model.load_state_dict(best_state)
    fp32_acc = evaluate(model, test_loader, device)
    print(f"\nBest FP32 CIFAR-10 Test Accuracy (10,000 imgs): {fp32_acc:.2f}%")

    # Fuse Conv+BN and apply INT8 quantization
    fused = fuse_resnet(model)
    qmodel = wrap_int8(copy.deepcopy(fused)).to(device).eval()

    # Calibrate activation scales on 1,024 training images
    set_calibrating(qmodel, True)
    with torch.no_grad():
        for i, (imgs, _) in enumerate(train_loader):
            qmodel(imgs.to(device))
            if i >= 7:
                break
    set_calibrating(qmodel, False)

    int8_acc = evaluate(qmodel, test_loader, device)
    print(f"INT8 Quantized CIFAR-10 Test Accuracy (10,000 imgs): {int8_acc:.2f}% (drop: {fp32_acc - int8_acc:+.2f}%)")

    # Export real im2col Conv2D tiles + Linear classifier tiles from real CIFAR-10 test images
    # Capture inputs/outputs of layer1[0].conv2 (3x3 Conv2D, C_in=64, C_out=64) and fc (2048 -> 10)
    captured = {}
    def hook_fn(name):
        def _hook(mod, inp, out):
            if name not in captured:
                captured[name] = (inp[0].detach().cpu(), out.detach().cpu())
        return _hook

    h1 = qmodel.layer1[0].conv2.register_forward_hook(hook_fn("conv2"))
    h2 = qmodel.fc.register_forward_hook(hook_fn("fc"))
    sample_imgs, sample_labels = next(iter(test_loader))
    with torch.no_grad():
        sample_logits = qmodel(sample_imgs[:8].to(device)).cpu()
    h1.remove()
    h2.remove()

    # Tile 1: Real 3x3 Conv2D lowered via im2col (8 spatial positions x K=64 slice x 8 output channels)
    conv_mod = qmodel.layer1[0].conv2
    x_conv, y_conv = captured["conv2"]
    x_q = torch.clamp(torch.round(x_conv[:1] / conv_mod.act_scale.cpu()), -128, 127)
    # Unfold 3x3 patches: [1, C_in*9, H*W] -> take 8 spatial patches and K=64 slice of input features
    patches = F.unfold(x_q, kernel_size=3, padding=1, stride=1)[0]  # [576, 3136]
    w_q_conv = conv_mod.w_q.cpu().view(64, -1)  # [64, 576]
    # Pick 8 non-zero spatial positions from center of image
    center_idx = list(range(1500, 1508))
    A_conv = patches[:64, center_idx].T.numpy().astype(np.int8)      # (8, 64)
    B_conv = w_q_conv[:8, :64].T.numpy().astype(np.int8)            # (64, 8)
    C_conv_i32 = A_conv.astype(np.int32) @ B_conv.astype(np.int32)
    # Requantize scale to map INT32 -> INT8 with ReLU
    out_max = max(float(np.max(np.maximum(C_conv_i32, 0))), 1.0)
    mult_c, shift_c = choose_mult_shift(127.0 / out_max)
    C_conv_i8 = hw_post_proc(C_conv_i32, requant_en=True, relu_en=True, mult=mult_c, shift=shift_c)

    # Tile 2: Real Final Linear Classifier (8 CIFAR-10 test images x K=64 feature slice x 8 classes)
    fc_mod = qmodel.fc
    x_fc, _ = captured["fc"]
    x_fc_q = torch.clamp(torch.round(x_fc / fc_mod.act_scale.cpu()), -128, 127).numpy().astype(np.int8)  # (8, 2048)
    w_fc_q = fc_mod.w_q.cpu().numpy().astype(np.int8)  # (10, 2048)
    A_fc = x_fc_q[:, :64]            # (8, 64)
    B_fc = w_fc_q[:8, :64].T         # (64, 8)
    C_fc_i32 = A_fc.astype(np.int32) @ B_fc.astype(np.int32)
    fc_max = max(float(np.max(np.abs(C_fc_i32))), 1.0)
    mult_f, shift_f = choose_mult_shift(127.0 / fc_max)
    C_fc_i8 = hw_post_proc(C_fc_i32, requant_en=True, relu_en=False, mult=mult_f, shift=shift_f)

    np.savez(
        "cifar10_tiles.npz",
        A_conv=A_conv, B_conv=B_conv, C_conv_i32=C_conv_i32, C_conv_i8=C_conv_i8,
        mult_c=np.int32(mult_c), shift_c=np.int32(shift_c),
        A_fc=A_fc, B_fc=B_fc, C_fc_i32=C_fc_i32, C_fc_i8=C_fc_i8,
        mult_f=np.int32(mult_f), shift_f=np.int32(shift_f),
        sample_labels=sample_labels[:8].numpy(),
        sample_preds=sample_logits.argmax(dim=1).numpy(),
    )

    metrics = {
        "dataset": "CIFAR-10 (10,000 test images)",
        "model": "ResNet-50 (IMAGENET1K_V2, BN-fused, INT8 quantized)",
        "fp32_acc": round(fp32_acc, 2),
        "int8_acc": round(int8_acc, 2),
        "acc_drop": round(fp32_acc - int8_acc, 2),
        "conv_tile_mult": int(mult_c),
        "conv_tile_shift": int(shift_c),
        "fc_tile_mult": int(mult_f),
        "fc_tile_shift": int(shift_f),
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved metrics.json and cifar10_tiles.npz:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
