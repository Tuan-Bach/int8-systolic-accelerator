# ModelSim / QuestaSim one-command simulation script
# Usage from project root: vsim -c -do scripts/sim_modelsim.do
# Or in ModelSim GUI:      do scripts/sim_modelsim.do

vlib work
vlog -sv rtl/pe.sv rtl/systolic_array.sv rtl/post_proc.sv rtl/gemm_axis_top.sv tb/tb_gemm_axis.sv
vsim -voptargs=+acc work.tb_gemm_axis

# Add key waves when running in GUI
if {[batch_mode] == 0} {
    add wave -divider "Clock & Reset"
    add wave sim:/tb_gemm_axis/clk sim:/tb_gemm_axis/aresetn
    add wave -divider "AXI-Stream Input"
    add wave -hex sim:/tb_gemm_axis/s_axis_tdata sim:/tb_gemm_axis/s_axis_tvalid sim:/tb_gemm_axis/s_axis_tready sim:/tb_gemm_axis/s_axis_tlast
    add wave -divider "FSM & Compute"
    add wave sim:/tb_gemm_axis/dut/state sim:/tb_gemm_axis/dut/k_len sim:/tb_gemm_axis/dut/cyc_cnt
    add wave -divider "AXI-Stream Output"
    add wave -dec sim:/tb_gemm_axis/m_axis_tdata sim:/tb_gemm_axis/m_axis_tvalid sim:/tb_gemm_axis/m_axis_tready sim:/tb_gemm_axis/m_axis_tlast
}

run -all
