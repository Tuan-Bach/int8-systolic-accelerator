"""Convert downloaded cifar10_tiles.npz into hex vectors for tb/tb_gemm_axis.sv."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NPZ_PATH = ROOT / "sim" / "cifar10_tiles.npz"
VEC_DIR = ROOT / "sim" / "vectors"


def pack_int8_word(vec: np.ndarray) -> str:
    word = 0
    for idx, val in enumerate(vec):
        word |= (int(val) & 0xFF) << (8 * idx)
    return f"{word:0{len(vec) * 2}x}"


def write_mat_a(path: Path, A: np.ndarray) -> None:
    # Column-major beats: beat k = A[0..N-1, k]
    with path.open("w") as f:
        for k in range(A.shape[1]):
            f.write(pack_int8_word(A[:, k]) + "\n")


def write_mat_b(path: Path, B: np.ndarray) -> None:
    # Row-major beats: beat k = B[k, 0..N-1]
    with path.open("w") as f:
        for k in range(B.shape[0]):
            f.write(pack_int8_word(B[k, :]) + "\n")


def write_mat_c(path: Path, C: np.ndarray) -> None:
    with path.open("w") as f:
        for val in C.flatten():
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")


def main() -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(NPZ_PATH)

    write_mat_a(VEC_DIR / "cifar10_conv_a.hex", d["A_conv"])
    write_mat_b(VEC_DIR / "cifar10_conv_b.hex", d["B_conv"])
    write_mat_c(VEC_DIR / "cifar10_conv_c32.hex", d["C_conv_i32"])
    write_mat_c(VEC_DIR / "cifar10_conv_c8.hex", d["C_conv_i8"].astype(np.int32))

    write_mat_a(VEC_DIR / "cifar10_fc_a.hex", d["A_fc"])
    write_mat_b(VEC_DIR / "cifar10_fc_b.hex", d["B_fc"])
    write_mat_c(VEC_DIR / "cifar10_fc_c32.hex", d["C_fc_i32"])
    write_mat_c(VEC_DIR / "cifar10_fc_c8.hex", d["C_fc_i8"].astype(np.int32))

    with (VEC_DIR / "cifar10_cfg.hex").open("w") as f:
        f.write(f"{int(d['mult_c']) & 0xFFFFFFFF:08x}\n")
        f.write(f"{int(d['shift_c']) & 0xFFFFFFFF:08x}\n")
        f.write(f"{int(d['mult_f']) & 0xFFFFFFFF:08x}\n")
        f.write(f"{int(d['shift_f']) & 0xFFFFFFFF:08x}\n")

    print("Exported CIFAR-10 RTL hex vectors to", VEC_DIR)
    print(f"  Conv2D tile: A={d['A_conv'].shape}, B={d['B_conv'].shape}, mult={int(d['mult_c'])}, shift={int(d['shift_c'])}")
    print(f"  Linear tile: A={d['A_fc'].shape}, B={d['B_fc'].shape}, mult={int(d['mult_f'])}, shift={int(d['shift_f'])}")
    print(f"  Sample 8 CIFAR-10 labels: {d['sample_labels'].tolist()}")
    print(f"  Sample 8 INT8 preds:      {d['sample_preds'].tolist()}")


if __name__ == "__main__":
    main()
