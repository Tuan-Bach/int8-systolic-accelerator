`timescale 1ns/1ps

// AXI4-Stream Wrapper for Parameterized N x N INT8 Systolic GEMM Accelerator
// with Optional ReLU + INT32->INT8 Fixed-Point Requantization Post-Processing.
//
// Stream Protocol:
//   1. S_LOAD_A : Send K beats on s_axis (beat k = column k of A: A[0..N-1][k]),
//                 with s_axis_tlast = 1 on beat K-1.
//   2. S_LOAD_B : Send K beats on s_axis (beat k = row k of B: B[k][0..N-1]),
//                 with s_axis_tlast = 1 on beat K-1.
//   3. S_COMPUTE: Automatically skews A and B into the N x N systolic array
//                 for K + 2*N - 2 cycles.
//   4. S_DRAIN  : Streams N*N results C[row][col] in row-major order on m_axis,
//                 passing through post_proc (raw INT32 or ReLU + INT8 requant),
//                 asserting m_axis_tlast on C[N-1][N-1].
module gemm_axis_top #(
    parameter int N      = 8,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32,
    parameter int MAX_K  = 64
) (
    input  logic                        clk,
    input  logic                        aresetn,

    // Control registers (AXI-Lite style configuration)
    input  logic                        cfg_requant_en,
    input  logic                        cfg_relu_en,
    input  logic [15:0]                 cfg_mult,
    input  logic [4:0]                  cfg_shift,

    // AXI4-Stream Slave (Input: N packed INT8 elements per beat)
    input  logic [N*DATA_W-1:0]         s_axis_tdata,
    input  logic                        s_axis_tvalid,
    output logic                        s_axis_tready,
    input  logic                        s_axis_tlast,

    // AXI4-Stream Master (Output: 1 INT32 or sign-extended INT8 per beat)
    output logic [ACC_W-1:0]            m_axis_tdata,
    output logic                        m_axis_tvalid,
    input  logic                        m_axis_tready,
    output logic                        m_axis_tlast
);

    localparam int ADDR_W = $clog2(MAX_K);
    localparam int K_W    = $clog2(MAX_K + 1);
    localparam int CYC_W  = $clog2(MAX_K + 2*N + 2);
    localparam int IDX_W  = $clog2(N);

    typedef enum logic [1:0] {
        S_LOAD_A  = 2'd0,
        S_LOAD_B  = 2'd1,
        S_COMPUTE = 2'd2,
        S_DRAIN   = 2'd3
    } state_t;

    state_t state;

    // On-chip scratchpad buffers for A (columns) and B (rows)
    logic [N*DATA_W-1:0] a_mem [0:MAX_K-1];
    logic [N*DATA_W-1:0] b_mem [0:MAX_K-1];

    logic [K_W-1:0]   k_cnt;
    logic [K_W-1:0]   k_len;
    logic [CYC_W-1:0] cyc_cnt;
    logic [CYC_W-1:0] total_cyc;

    logic [IDX_W-1:0] drain_r;
    logic [IDX_W-1:0] drain_c;

    // Systolic array signals
    logic                                  sa_clear;
    logic                                  sa_en;
    logic signed [N-1:0][DATA_W-1:0]       sa_a_in;
    logic signed [N-1:0][DATA_W-1:0]       sa_b_in;
    logic signed [N-1:0][N-1:0][ACC_W-1:0] sa_c_out;
    logic signed [ACC_W-1:0]               pp_out;

    assign total_cyc     = CYC_W'(k_len) + CYC_W'(2*N - 2);
    assign s_axis_tready = (state == S_LOAD_A) || (state == S_LOAD_B);
    assign sa_clear      = (state == S_LOAD_A);
    assign sa_en         = (state == S_COMPUTE);

    // Skewed input feeder: row i gets A[i][cyc - i], col j gets B[cyc - j][j]
    always_comb begin
        for (int i = 0; i < N; i++) begin
            if (state == S_COMPUTE && cyc_cnt >= CYC_W'(i) && cyc_cnt < (CYC_W'(i) + CYC_W'(k_len))) begin
                sa_a_in[i] = signed'(a_mem[ADDR_W'(cyc_cnt - CYC_W'(i))][i*DATA_W +: DATA_W]);
            end else begin
                sa_a_in[i] = '0;
            end
        end

        for (int j = 0; j < N; j++) begin
            if (state == S_COMPUTE && cyc_cnt >= CYC_W'(j) && cyc_cnt < (CYC_W'(j) + CYC_W'(k_len))) begin
                sa_b_in[j] = signed'(b_mem[ADDR_W'(cyc_cnt - CYC_W'(j))][j*DATA_W +: DATA_W]);
            end else begin
                sa_b_in[j] = '0;
            end
        end
    end

    // Post-processing stage (optional ReLU + INT32->INT8 requantization)
    post_proc #(
        .ACC_W (ACC_W),
        .DATA_W(DATA_W)
    ) u_post_proc (
        .acc_in    (sa_c_out[drain_r][drain_c]),
        .requant_en(cfg_requant_en),
        .relu_en   (cfg_relu_en),
        .mult      (cfg_mult),
        .shift     (cfg_shift),
        .data_out  (pp_out)
    );

    // Output AXI-Stream driver
    assign m_axis_tvalid = (state == S_DRAIN);
    assign m_axis_tdata  = pp_out;
    assign m_axis_tlast  = (state == S_DRAIN) && (drain_r == IDX_W'(N - 1)) && (drain_c == IDX_W'(N - 1));

    // Main FSM
    always_ff @(posedge clk or negedge aresetn) begin
        if (!aresetn) begin
            state   <= S_LOAD_A;
            k_cnt   <= '0;
            k_len   <= '0;
            cyc_cnt <= '0;
            drain_r <= '0;
            drain_c <= '0;
        end else begin
            case (state)
                S_LOAD_A: begin
                    if (s_axis_tvalid && s_axis_tready) begin
                        a_mem[ADDR_W'(k_cnt)] <= s_axis_tdata;
                        if (s_axis_tlast || k_cnt == K_W'(MAX_K - 1)) begin
                            k_len <= k_cnt + K_W'(1);
                            k_cnt <= '0;
                            state <= S_LOAD_B;
                        end else begin
                            k_cnt <= k_cnt + K_W'(1);
                        end
                    end
                end

                S_LOAD_B: begin
                    if (s_axis_tvalid && s_axis_tready) begin
                        b_mem[ADDR_W'(k_cnt)] <= s_axis_tdata;
                        if (s_axis_tlast || k_cnt == (k_len - K_W'(1))) begin
                            k_cnt   <= '0;
                            cyc_cnt <= '0;
                            state   <= S_COMPUTE;
                        end else begin
                            k_cnt <= k_cnt + K_W'(1);
                        end
                    end
                end

                S_COMPUTE: begin
                    if (cyc_cnt == total_cyc - CYC_W'(1)) begin
                        drain_r <= '0;
                        drain_c <= '0;
                        state   <= S_DRAIN;
                    end else begin
                        cyc_cnt <= cyc_cnt + CYC_W'(1);
                    end
                end

                S_DRAIN: begin
                    if (m_axis_tvalid && m_axis_tready) begin
                        if (drain_c == IDX_W'(N - 1)) begin
                            drain_c <= '0;
                            if (drain_r == IDX_W'(N - 1)) begin
                                drain_r <= '0;
                                k_cnt   <= '0;
                                state   <= S_LOAD_A;
                            end else begin
                                drain_r <= drain_r + IDX_W'(1);
                            end
                        end else begin
                            drain_c <= drain_c + IDX_W'(1);
                        end
                    end
                end

                default: state <= S_LOAD_A;
            endcase
        end
    end

    // Systolic Array Instance
    systolic_array #(
        .N     (N),
        .DATA_W(DATA_W),
        .ACC_W (ACC_W)
    ) u_systolic_array (
        .clk      (clk),
        .aresetn  (aresetn),
        .clear_acc(sa_clear),
        .en       (sa_en),
        .a_in     (sa_a_in),
        .b_in     (sa_b_in),
        .c_out    (sa_c_out)
    );

`ifndef SYNTHESIS
    // AXI4-Stream Master Protocol Assertions:
    // While m_axis_tvalid && !m_axis_tready, tvalid/tdata/tlast must remain stable.
    logic             prev_stall;
    logic [ACC_W-1:0] prev_tdata;
    logic             prev_tlast;

    always_ff @(posedge clk or negedge aresetn) begin
        if (!aresetn) begin
            prev_stall <= 1'b0;
            prev_tdata <= '0;
            prev_tlast <= 1'b0;
        end else begin
            if (prev_stall) begin
                assert (m_axis_tvalid === 1'b1)
                    else $fatal(1, "[SVA] AXI-Stream violation: m_axis_tvalid dropped during backpressure");
                assert (m_axis_tdata === prev_tdata)
                    else $fatal(1, "[SVA] AXI-Stream violation: m_axis_tdata changed during backpressure");
                assert (m_axis_tlast === prev_tlast)
                    else $fatal(1, "[SVA] AXI-Stream violation: m_axis_tlast changed during backpressure");
            end
            prev_stall <= m_axis_tvalid && !m_axis_tready;
            prev_tdata <= m_axis_tdata;
            prev_tlast <= m_axis_tlast;
        end
    end
`endif

endmodule
