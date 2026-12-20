`timescale 1ns/1ps

// Processing Element (PE) for Output-Stationary INT8 Systolic Array
// Performs signed INT8 x INT8 -> INT32 multiply-accumulate while forwarding
// activation (a) east and weight (b) south by one clock cycle.
module pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     aresetn,
    input  logic                     clear_acc,
    input  logic                     en,
    input  logic signed [DATA_W-1:0] a_in,
    input  logic signed [DATA_W-1:0] b_in,
    output logic signed [DATA_W-1:0] a_out,
    output logic signed [DATA_W-1:0] b_out,
    output logic signed [ACC_W-1:0]  acc_out
);

    logic signed [2*DATA_W-1:0] prod;
    assign prod = a_in * b_in;

    always_ff @(posedge clk or negedge aresetn) begin
        if (!aresetn) begin
            a_out   <= '0;
            b_out   <= '0;
            acc_out <= '0;
        end else if (clear_acc) begin
            a_out   <= '0;
            b_out   <= '0;
            acc_out <= '0;
        end else if (en) begin
            a_out   <= a_in;
            b_out   <= b_in;
            acc_out <= acc_out + ACC_W'(prod);
        end
    end

endmodule
