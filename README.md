# Parameterized 8×8 INT8 Systolic Array AI Accelerator (SystemVerilog)

Synthesizable SystemVerilog RTL for an **Output-Stationary 8×8 INT8 Systolic Array GEMM Accelerator** with **ReLU + INT32→INT8 fixed-point requantization** and an **AXI4-Stream** interface, verified bit-exact against a quantized **ViT-Base/16** model on **CIFAR-10**.

## Architecture
- **`rtl/pe.sv`** — Signed `INT8 × INT8 → INT32` MAC Processing Element with registered east/south forwarding.
- **`rtl/systolic_array.sv`** — Parameterized `8×8` (64 PEs) output-stationary systolic mesh computing $C_{8\times 8} = A_{8\times K} \cdot B_{K\times 8}$ in $K + 2N - 2$ compute cycles.
- **`rtl/post_proc.sv`** — Configurable post-processing stage: optional `ReLU` + fixed-point `INT32 → INT8` requantization (`(val * mult + round) >>> shift`, clamped to `[-128, 127]`).
- **`rtl/gemm_axis_top.sv`** — AXI4-Stream slave (64-bit, 8 packed INT8s/beat) and master (32-bit/beat) with scratchpad buffers, automatic input skewing, `tvalid`/`tready` backpressure, and built-in **AXI4-Stream protocol assertions**.

## Verified Results
| Benchmark / Suite | Result | Details |
|---|---|---|
| **CIFAR-10 FP32 Baseline** | **97.88%** (`9,788/10,000`) | Pretrained ViT-Base/16 (`aaraki/vit-base-patch16-224-in21k-finetuned-cifar10`) |
| **CIFAR-10 INT8 Quantized** | **97.88%** (`9,788/10,000`) | All **73 Linear GEMM layers** quantized to symmetric INT8 (`0.00%` accuracy drop) |
| **Randomized RTL Stress Suite** | **50/50 PASS** | Variable $K \in [1, 64]$, random ReLU/requant configs, random AXI-Stream stalls + SVA |
| **Real CIFAR-10 ViT RTL Tiles** | **4/4 PASS (0 errors)** | MLP FC1 & Classifier (`8×64 × 64×8`), both raw INT32 and ReLU+INT8 requant modes |
| **Waveform Trace** | `sim/gemm_wave.vcd` | Generated with Verilator 5.032 (`-Wall`, 0 warnings) |

## How to Reproduce
1. **Quantize ViT-Base/16 on CIFAR-10 & export RTL hex vectors:**
   ```powershell
   $env:HF_HUB_DISABLE_XET = "1"
   python scripts/quantize_vit_cifar10.py
   ```
2. **Run in ModelSim / QuestaSim:**
   ```tcl
   vsim -do scripts/sim_modelsim.do
   ```
3. **Run in Verilator (WSL/Linux):**
   ```bash
   verilator --binary --timing --trace -DDUMP_VCD -Wall -Wno-DECLFILENAME \
     rtl/pe.sv rtl/systolic_array.sv rtl/post_proc.sv rtl/gemm_axis_top.sv tb/tb_gemm_axis.sv \
     --top-module tb_gemm_axis
   ./obj_dir/Vtb_gemm_axis
   ```
