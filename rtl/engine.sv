// Projection engine and a direct-mapped KV window with word parity.
// Each token takes 64 words per layer (32 keys and 32 values).
module engine(
 input logic clk, reset, start, we_w, we_x,
 input logic [5:0] addr,
 input logic [31:0] wdata,
 input logic [63:0] xdata,
 output logic busy, valid, done,
 output logic [3:0] index,
 output logic signed [31:0] result,
 input logic [11:0] slot,
 input logic store_kv, inject,
 input logic [63:0] payload,
 output logic [63:0] fetched,
 output logic corrupt
);
 projection #(.LANES(8)) core(.*);
 logic [63:0] mem [0:4095];
 logic parity [0:4095];
 always_ff @(posedge clk) begin
   if (store_kv) begin
     mem[slot] <= payload;
     parity[slot] <= ^payload;
   end else if (inject) mem[slot] <= mem[slot] ^ 64'h10000000000;
 end
 assign fetched = mem[slot];
 assign corrupt = (^fetched) != parity[slot];
endmodule
