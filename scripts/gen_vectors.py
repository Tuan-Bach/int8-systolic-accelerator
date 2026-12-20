"""
Generate quantized INT8 GEMM test vectors and run a cycle-accurate Python model
matching rtl/pe.sv, rtl/systolic_array.sv, and rtl/gemm_axis_top.sv.
"""
from pathlib import Path
import numpy as np

N = 8
OUT_DIR = Path(__file__).resolve().parent.parent / "sim" / "vectors"


def pack_int8_word(vec: np.ndarray) -> str:
    """Pack N int8 elements into a 64-bit hex word: element 0 in LSB [7:0]."""
    word = 0
    for idx, val in enumerate(vec):
        word |= (int(val) & 0xFF) << (8 * idx)
    return f"{word:0{N * 2}x}"


def sim_systolic_cycle_accurate(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cycle-accurate model of rtl/systolic_array.sv + gemm_axis_top.sv skewing."""
    assert A.shape[0] == N and B.shape[1] == N and A.shape[1] == B.shape[0]
    K = A.shape[1]
    total_cyc = K + 2 * N - 2

    a_reg = np.zeros((N, N), dtype=np.int32)
    b_reg = np.zeros((N, N), dtype=np.int32)
    acc = np.zeros((N, N), dtype=np.int32)

    for cyc in range(total_cyc):
        sa_a_in = np.zeros(N, dtype=np.int32)
        sa_b_in = np.zeros(N, dtype=np.int32)
        for i in range(N):
            if i <= cyc < i + K:
                sa_a_in[i] = int(A[i, cyc - i])
        for j in range(N):
            if j <= cyc < j + K:
                sa_b_in[j] = int(B[cyc - j, j])

        next_a = np.zeros_like(a_reg)
        next_b = np.zeros_like(b_reg)
        next_acc = acc.copy()

        for i in range(N):
            for j in range(N):
                a_in = sa_a_in[i] if j == 0 else a_reg[i, j - 1]
                b_in = sa_b_in[j] if i == 0 else b_reg[i - 1, j]
                next_a[i, j] = a_in
                next_b[i, j] = b_in
                next_acc[i, j] = acc[i, j] + a_in * b_in

        a_reg, b_reg, acc = next_a, next_b, next_acc

    return acc


def write_case(idx: int, name: str, A: np.ndarray, B: np.ndarray) -> None:
    A = A.astype(np.int8)
    B = B.astype(np.int8)
    golden = A.astype(np.int32) @ B.astype(np.int32)
    sim_out = sim_systolic_cycle_accurate(A, B)

    assert np.array_equal(golden, sim_out), f"Cycle-accurate mismatch in {name}!"

    K = A.shape[1]
    # A is stored column-by-column: beat k = A[0..N-1, k]
    with (OUT_DIR / f"t{idx}_a.hex").open("w") as f:
        for k in range(K):
            f.write(pack_int8_word(A[:, k]) + "\n")

    # B is stored row-by-row: beat k = B[k, 0..N-1]
    with (OUT_DIR / f"t{idx}_b.hex").open("w") as f:
        for k in range(K):
            f.write(pack_int8_word(B[k, :]) + "\n")

    # C is stored row-major as 32-bit two's complement hex
    with (OUT_DIR / f"t{idx}_c.hex").open("w") as f:
        for val in golden.flatten():
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    compute_cyc = K + 2 * N - 2
    print(f"[OK] t{idx} ({name:14s}) | A={A.shape} B={B.shape} | compute={compute_cyc:2d} cyc | exact match")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Test 0: K=1 minimum inner dimension
    write_case(0, "k1_min_edge", rng.integers(-128, 128, size=(N, 1)), rng.integers(-128, 128, size=(1, N)))

    # Test 1: K=8 signed extreme values (-128, 127)
    A1 = np.full((N, 8), -128, dtype=np.int8)
    B1 = np.full((8, N), -128, dtype=np.int8)
    A1[:, 1::2] = 127
    B1[1::2, :] = 127
    write_case(1, "k8_extremes", A1, B1)

    # Test 2: K=16 tiled GEMM
    write_case(2, "k16_tiled_gemm", rng.integers(-128, 128, size=(N, 16)), rng.integers(-128, 128, size=(16, N)))

    # Test 3: K=32 quantized neural network layer (symmetric INT8 quantization)
    fp_act = rng.normal(0.0, 1.0, size=(N, 32))
    fp_wgt = rng.normal(0.0, 0.5, size=(32, N))
    q_act = np.clip(np.round(fp_act / (np.max(np.abs(fp_act)) / 127.0)), -128, 127).astype(np.int8)
    q_wgt = np.clip(np.round(fp_wgt / (np.max(np.abs(fp_wgt)) / 127.0)), -128, 127).astype(np.int8)
    write_case(3, "k32_nn_stalls", q_act, q_wgt)

    print(f"\nVectors written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
