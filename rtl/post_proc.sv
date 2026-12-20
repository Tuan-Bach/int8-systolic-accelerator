`timescale 1ns/1ps

// Quantized Neural Network Post-Processing Unit
// Performs optional ReLU + fixed-point requantization (INT32 -> INT8 with round-half-up & saturation):
//   y = clamp( (relu(acc_in) * mult + (1 << (shift-1))) >>> shift, -128, 127 )
module post_proc #(
    parameter int ACC_W  = 32,
    parameter int DATA_W = 8
) (
    input  logic signed [ACC_W-1:0]  acc_in,
    input  logic                     requant_en,
    input  logic                     relu_en,
    input  logic [15:0]              mult,
    input  logic [4:0]               shift,
    output logic signed [ACC_W-1:0]  data_out
);

    logic signed [ACC_W-1:0] relu_val;
    logic signed [48:0]      scaled;
    logic signed [48:0]      round_bias;
    logic signed [48:0]      shifted;
    logic signed [DATA_W-1:0] clamped;

    always_comb begin
        relu_val = (relu_en && acc_in[ACC_W-1]) ? '0 : acc_in;
        scaled   = $signed({{17{relu_val[ACC_W-1]}}, relu_val}) * $signed({33'd0, mult});

        if (shift != 5'd0) begin
            round_bias = 49'sd1 <<< (shift - 5'd1);
            shifted    = (scaled + round_bias) >>> shift;
        end else begin
            round_bias = 49'sd0;
            shifted    = scaled;
        end

        if (shifted > 49'sd127) begin
            clamped = 8'sd127;
        end else if (shifted < -49'sd128) begin
            clamped = -8'sd128;
        end else begin
            clamped = shifted[DATA_W-1:0];
        end

        if (requant_en) begin
            data_out = {{(ACC_W-DATA_W){clamped[DATA_W-1]}}, clamped};
        end else begin
            data_out = relu_val;
        end
    end

endmodule
