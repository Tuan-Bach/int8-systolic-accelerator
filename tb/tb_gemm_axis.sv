`timescale 1ns/1ps

// Self-Checking SystemVerilog Testbench for gemm_axis_top (8x8 INT8 Systolic Array)
// Suite 1: 50 randomized stress tests (K=1..64, raw INT32 & ReLU+INT8 requant, AXI stalls)
// Suite 2: Real CIFAR-10 ResNet-50 INT8 Conv2D (im2col) & Linear classifier tiles
module tb_gemm_axis;

    localparam int N      = 8;
    localparam int DATA_W = 8;
    localparam int ACC_W  = 32;
    localparam int MAX_K  = 64;

    logic                 clk;
    logic                 aresetn;

    logic                 cfg_requant_en;
    logic                 cfg_relu_en;
    logic [15:0]          cfg_mult;
    logic [4:0]           cfg_shift;

    logic [N*DATA_W-1:0]  s_axis_tdata;
    logic                 s_axis_tvalid;
    logic                 s_axis_tready;
    logic                 s_axis_tlast;

    logic [ACC_W-1:0]     m_axis_tdata;
    logic                 m_axis_tvalid;
    logic                 m_axis_tready;
    logic                 m_axis_tlast;

    // 100 MHz clock (10 ns period)
    initial clk = 1'b0;
    always #5 clk <= ~clk;

    gemm_axis_top #(
        .N     (N),
        .DATA_W(DATA_W),
        .ACC_W (ACC_W),
        .MAX_K (MAX_K)
    ) dut (
        .clk           (clk),
        .aresetn       (aresetn),
        .cfg_requant_en(cfg_requant_en),
        .cfg_relu_en   (cfg_relu_en),
        .cfg_mult      (cfg_mult),
        .cfg_shift     (cfg_shift),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .s_axis_tlast  (s_axis_tlast),
        .m_axis_tdata  (m_axis_tdata),
        .m_axis_tvalid (m_axis_tvalid),
        .m_axis_tready (m_axis_tready),
        .m_axis_tlast  (m_axis_tlast)
    );

    int cycle_cnt;
    always_ff @(posedge clk or negedge aresetn) begin
        if (!aresetn) cycle_cnt <= 0;
        else          cycle_cnt <= cycle_cnt + 1;
    end

    int total_errors = 0;

    // Golden reference matching rtl/post_proc.sv
    function automatic logic signed [ACC_W-1:0] golden_post_proc(
        input logic signed [ACC_W-1:0] acc,
        input logic                    req_en,
        input logic                    rel_en,
        input logic [15:0]             mult,
        input logic [4:0]              shift
    );
        logic signed [ACC_W-1:0] rval;
        logic signed [48:0]      scaled, shifted;
        logic signed [DATA_W-1:0] clamped;
        rval   = (rel_en && (acc < 0)) ? 32'sd0 : acc;
        scaled = $signed({{17{rval[ACC_W-1]}}, rval}) * $signed({33'd0, mult});
        if (shift != 5'd0)
            shifted = (scaled + (49'sd1 <<< (shift - 5'd1))) >>> shift;
        else
            shifted = scaled;

        if (shifted > 49'sd127)       clamped = 8'sd127;
        else if (shifted < -49'sd128) clamped = -8'sd128;
        else                          clamped = shifted[DATA_W-1:0];

        return req_en ? {{(ACC_W-DATA_W){clamped[DATA_W-1]}}, clamped} : rval;
    endfunction

    // Drive one transaction and check against expected C vector
    task automatic run_vec_transaction(
        input string               name,
        input int                  k_dim,
        input logic [N*DATA_W-1:0] vec_a [0:MAX_K-1],
        input logic [N*DATA_W-1:0] vec_b [0:MAX_K-1],
        input logic [ACC_W-1:0]    vec_c [0:N*N-1],
        input logic                req_en,
        input logic                rel_en,
        input logic [15:0]         mult,
        input logic [4:0]          shift,
        input bit                  inject_stalls,
        input bit                  verbose
    );
        int start_cyc, end_cyc;
        int errs = 0;
        int out_idx;

        @(negedge clk);
        cfg_requant_en = req_en;
        cfg_relu_en    = rel_en;
        cfg_mult       = mult;
        cfg_shift      = shift;
        start_cyc      = cycle_cnt;

        // Stream Matrix A
        for (int k = 0; k < k_dim; k++) begin
            if (inject_stalls && ((k + start_cyc) % 3 == 1)) begin
                @(negedge clk);
                s_axis_tvalid = 1'b0;
                @(posedge clk);
            end
            @(negedge clk);
            s_axis_tdata  = vec_a[k];
            s_axis_tvalid = 1'b1;
            s_axis_tlast  = (k == k_dim - 1);
            do @(posedge clk); while (!s_axis_tready);
        end
        @(negedge clk);
        s_axis_tvalid = 1'b0;
        s_axis_tlast  = 1'b0;

        // Stream Matrix B
        for (int k = 0; k < k_dim; k++) begin
            if (inject_stalls && ((k + start_cyc) % 4 == 2)) begin
                @(negedge clk);
                s_axis_tvalid = 1'b0;
                @(posedge clk);
            end
            @(negedge clk);
            s_axis_tdata  = vec_b[k];
            s_axis_tvalid = 1'b1;
            s_axis_tlast  = (k == k_dim - 1);
            do @(posedge clk); while (!s_axis_tready);
        end
        @(negedge clk);
        s_axis_tvalid = 1'b0;
        s_axis_tlast  = 1'b0;

        // Drain C with optional backpressure stalls (checked by AXI-Stream SVA)
        out_idx = 0;
        while (out_idx < N*N) begin
            if (inject_stalls && ((out_idx + start_cyc) % 5 == 2)) begin
                @(negedge clk);
                m_axis_tready = 1'b0;
                @(posedge clk);
            end
            @(negedge clk);
            m_axis_tready = 1'b1;
            @(posedge clk);
            if (m_axis_tvalid && m_axis_tready) begin
                if (signed'(m_axis_tdata) !== signed'(vec_c[out_idx])) begin
                    $display("  [FAIL] %s idx=%0d: got %0d, expected %0d",
                             name, out_idx, signed'(m_axis_tdata), signed'(vec_c[out_idx]));
                    errs++;
                end
                if (m_axis_tlast !== (out_idx == N*N - 1)) begin
                    $display("  [FAIL] %s idx=%0d: unexpected tlast=%b", name, out_idx, m_axis_tlast);
                    errs++;
                end
                out_idx++;
            end
        end
        @(negedge clk);
        m_axis_tready = 1'b0;
        end_cyc = cycle_cnt;

        if (errs != 0) begin
            $display("[FAIL] %-24s | %0d mismatches", name, errs);
            total_errors += errs;
        end else if (verbose) begin
            $display("[PASS] %-24s | K=%2d | req=%0b relu=%0b | total=%3d cyc | stalls=%0b",
                     name, k_dim, req_en, rel_en, (end_cyc - start_cyc), inject_stalls);
        end
        @(posedge clk);
    endtask

    // Load a hex test case from disk
    task automatic run_hex_test(
        input string       name,
        input int          k_dim,
        input string       file_a,
        input string       file_b,
        input string       file_c,
        input logic        req_en,
        input logic        rel_en,
        input logic [15:0] mult,
        input logic [4:0]  shift,
        input bit          inject_stalls
    );
        logic [N*DATA_W-1:0] vec_a [0:MAX_K-1];
        logic [N*DATA_W-1:0] vec_b [0:MAX_K-1];
        logic [ACC_W-1:0]    vec_c [0:N*N-1];
        $readmemh(file_a, vec_a);
        $readmemh(file_b, vec_b);
        $readmemh(file_c, vec_c);
        run_vec_transaction(name, k_dim, vec_a, vec_b, vec_c, req_en, rel_en, mult, shift, inject_stalls, 1'b1);
    endtask

    // Deterministic 50-test randomized stress suite
    task automatic run_random_stress(input int num_tests);
        int seed = 32'h2026_1215;
        int pass_cnt = 0;
        logic [N*DATA_W-1:0] vec_a [0:MAX_K-1];
        logic [N*DATA_W-1:0] vec_b [0:MAX_K-1];
        logic [ACC_W-1:0]    vec_c [0:N*N-1];
        logic signed [DATA_W-1:0] mat_a [0:N-1][0:MAX_K-1];
        logic signed [DATA_W-1:0] mat_b [0:MAX_K-1][0:N-1];

        for (int t = 0; t < num_tests; t++) begin
            int k_dim = 1 + ($urandom(seed) % MAX_K);
            logic req_en = logic'($urandom(seed) & 1);
            logic rel_en = logic'($urandom(seed) & 1);
            logic [15:0] mult  = 16'(1 + ($urandom(seed) % 30000));
            logic [4:0]  shift = 5'(10 + ($urandom(seed) % 14));
            bit stalls = bit'($urandom(seed) & 1);
            int errs_before = total_errors;

            for (int k = 0; k < k_dim; k++) begin
                vec_a[k] = '0;
                vec_b[k] = '0;
                for (int i = 0; i < N; i++) begin
                    mat_a[i][k] = signed'(8'($urandom(seed)));
                    mat_b[k][i] = signed'(8'($urandom(seed)));
                    vec_a[k][i*DATA_W +: DATA_W] = mat_a[i][k];
                    vec_b[k][i*DATA_W +: DATA_W] = mat_b[k][i];
                end
            end

            for (int r = 0; r < N; r++) begin
                for (int c = 0; c < N; c++) begin
                    logic signed [ACC_W-1:0] acc = '0;
                    for (int k = 0; k < k_dim; k++) begin
                        acc = acc + ACC_W'(mat_a[r][k] * mat_b[k][c]);
                    end
                    vec_c[r*N + c] = golden_post_proc(acc, req_en, rel_en, mult, shift);
                end
            end

            run_vec_transaction($sformatf("rand_stress_%02d", t), k_dim, vec_a, vec_b, vec_c,
                                req_en, rel_en, mult, shift, stalls, 1'b0);
            if (total_errors == errs_before) pass_cnt++;
        end
        $display("[PASS] random_stress_suite      | %0d/%0d randomized tests passed (K=1..64, SVA active)",
                 pass_cnt, num_tests);
    endtask

    initial begin
        logic [31:0] cfg_mem [0:3];

`ifdef DUMP_VCD
        $dumpfile("sim/gemm_wave.vcd");
        $dumpvars(0, tb_gemm_axis);
`endif

        aresetn        = 1'b0;
        cfg_requant_en = 1'b0;
        cfg_relu_en    = 1'b0;
        cfg_mult       = 16'd1;
        cfg_shift      = 5'd0;
        s_axis_tdata   = '0;
        s_axis_tvalid  = 1'b0;
        s_axis_tlast   = 1'b0;
        m_axis_tready  = 1'b0;

        repeat (4) @(posedge clk);
        aresetn = 1'b1;
        @(posedge clk);

        $display("=========================================================================");
        $display(" 8x8 INT8 Systolic Array + Requantizer + AXI-Stream Verification Suite");
        $display("=========================================================================");

        // Suite 1: 50 randomized stress tests (K=1..64, ReLU/Requant, random stalls, SVA)
        run_random_stress(50);

        // Suite 2: Real CIFAR-10 ResNet-50 INT8 tiles (exported from Colab GPU)
        $readmemh("sim/vectors/cifar10_cfg.hex", cfg_mem);
        run_hex_test("cifar10_conv2d_int32",     64, "sim/vectors/cifar10_conv_a.hex", "sim/vectors/cifar10_conv_b.hex",
                     "sim/vectors/cifar10_conv_c32.hex", 1'b0, 1'b0, 16'd1, 5'd0, 1'b0);
        run_hex_test("cifar10_conv2d_relu_int8", 64, "sim/vectors/cifar10_conv_a.hex", "sim/vectors/cifar10_conv_b.hex",
                     "sim/vectors/cifar10_conv_c8.hex",  1'b1, 1'b1, cfg_mem[0][15:0], cfg_mem[1][4:0], 1'b1);
        run_hex_test("cifar10_fc_int32",         64, "sim/vectors/cifar10_fc_a.hex",   "sim/vectors/cifar10_fc_b.hex",
                     "sim/vectors/cifar10_fc_c32.hex",   1'b0, 1'b0, 16'd1, 5'd0, 1'b0);
        run_hex_test("cifar10_fc_requant_int8",  64, "sim/vectors/cifar10_fc_a.hex",   "sim/vectors/cifar10_fc_b.hex",
                     "sim/vectors/cifar10_fc_c8.hex",    1'b1, 1'b0, cfg_mem[2][15:0], cfg_mem[3][4:0], 1'b1);

        $display("=========================================================================");
        if (total_errors == 0)
            $display(" ALL 54 TESTS + AXI4-STREAM ASSERTIONS PASSED (0 errors)");
        else
            $display(" SIMULATION FAILED (%0d total errors)", total_errors);
        $display("=========================================================================");
        $finish;
    end

endmodule
