// Fixed 16 x 32 signed projection. One 32-bit weight word holds eight INT4s.
// Load all words before start. Writes and start are ignored during busy.
module projection #(parameter int LANES=8)(
 input logic clk, reset, start, we_w, we_x,
 input logic [5:0] addr,
 input logic [31:0] wdata,
 input logic [63:0] xdata,
 output logic busy, valid, done,
 output logic [3:0] index,
 output logic signed [31:0] result
);
 logic [31:0] weights [0:63];
 logic [63:0] vector_mem [0:3];
 logic [3:0] row;
 logic [4:0] col;
 logic signed [31:0] acc, sum;
 logic signed [3:0] w;
 logic signed [7:0] x;
 always_comb begin
   sum = acc;
   for (int i=0; i<LANES; i++) begin
     w = weights[{row,col[4:3]}][(int'(col[2:0])+i)*4 +: 4];
     x = vector_mem[col[4:3]][(int'(col[2:0])+i)*8 +: 8];
     sum = sum + w*x;
   end
 end
 always_ff @(posedge clk) begin
   valid <= 0;
   done <= 0;
   if (reset) begin
     busy <= 0;
     row <= 0;
     col <= 0;
     acc <= 0;
     index <= 0;
     result <= 0;
   end else if (!busy) begin
     if (we_w) weights[addr] <= wdata;
     if (we_x && addr < 4) vector_mem[addr[1:0]] <= xdata;
     if (start) begin
       busy <= 1;
       row <= 0;
       col <= 0;
       acc <= 0;
     end
   end else if (col == 5'(32-LANES)) begin
     valid <= 1;
     result <= sum;
     index <= row;
     acc <= 0;
     col <= 0;
     row <= row+1;
     if (row==15) begin
       busy <= 0;
       done <= 1;
     end
   end else begin
     acc <= sum;
     col <= col + 5'(LANES);
   end
 end
endmodule
