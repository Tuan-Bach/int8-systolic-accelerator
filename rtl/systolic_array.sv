`timescale 1ns/1ps

// Parameterized N x N Output-Stationary INT8 Systolic Array
// Computes C[N][N] = A[N][K] * B[K][N] over K + 2*N - 2 compute cycles.
module systolic_array #(
    parameter int N      = 8,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                                   clk,
    input  logic                                   aresetn,
    input  logic                                   clear_acc,
    input  logic                                   en,
    input  logic signed [N-1:0][DATA_W-1:0]        a_in,
    input  logic signed [N-1:0][DATA_W-1:0]        b_in,
    output logic signed [N-1:0][N-1:0][ACC_W-1:0]  c_out
);

    // Internal east-bound (a) and south-bound (b) interconnects
    logic signed [DATA_W-1:0] a_wire [0:N-1][0:N];
    logic signed [DATA_W-1:0] b_wire [0:N][0:N-1];

    genvar i, j;
    generate
        for (i = 0; i < N; i++) begin : gen_in_a
            assign a_wire[i][0] = $signed(a_in[i]);
        end
        for (j = 0; j < N; j++) begin : gen_in_b
            assign b_wire[0][j] = $signed(b_in[j]);
        end

        for (i = 0; i < N; i++) begin : gen_row
            for (j = 0; j < N; j++) begin : gen_col
                pe #(
                    .DATA_W(DATA_W),
                    .ACC_W (ACC_W)
                ) u_pe (
                    .clk      (clk),
                    .aresetn  (aresetn),
                    .clear_acc(clear_acc),
                    .en       (en),
                    .a_in     (a_wire[i][j]),
                    .b_in     (b_wire[i][j]),
                    .a_out    (a_wire[i][j+1]),
                    .b_out    (b_wire[i+1][j]),
                    .acc_out  (c_out[i][j])
                );
            end
        end
    endgenerate

endmodule
