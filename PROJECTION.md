# EdgeForge 0.1 | Quantized projection simulator

A standalone SystemVerilog learning project inspired by Michael Ayles' [kev-gpt](https://github.com/MichaelAyles/kev-gpt). This first experiment isolates a dense linear layer. It uses synthetic integer data and requires no weights, cloud account, Python, Vivado or FPGA.

## Run on a Mac

Unzip, open Terminal in the EdgeForge folder and ensure Xcode Command Line Tools are installed (run `xcode-select --install` if missing). With [Homebrew](https://brew.sh) installed, run

```sh
brew install verilator
verilator --version
make test
```

Look for three PASS lines matching RESULTS.txt. The command exits nonzero on any failure. Use `make clean` before changing toolchains. If using GitHub, the optional manual Actions workflow runs the same test on macOS after you commit the files to your own repository. No workflow runs automatically.

## Experiment

Each of 16 output rows is a sum of 32 signed INT4 weights times signed INT8 inputs, accumulated in 32 bits. The C++ harness computes an independent 64-bit scalar reference from unpacked values. Seed 2026 repeats the same cases across builds. Tests include all four extreme sign combinations, a zero vector, random data, matrix reuse, reset mid-run, ignored writes while busy, output order and exact timing.

| Parallel multiplies | Compute cycles | With input and start | With fresh weights too |
|---:|---:|---:|---:|
| 1 | 512 | 517 | 581 |
| 4 | 128 | 133 | 197 |
| 8 | 64 | 69 | 133 |

Compute counts rising edges after accepting start through done inclusive. Other columns add four input writes, one start and optionally 64 weight writes, excluding idle checks. The eight-lane version saves 64 of 133 cycles when reusing weights. This assumes one local write per cycle. No external bus is modeled.

## Interface

Use LANES 1, 4 or 8. Reset is synchronous and clears control state while retaining memories. Initialize both memories before first use. While idle write weights in row-major order to addresses 0–63 and inputs to 0–3. Each word stores eight values with the first in the least significant bits. Pulse start for one cycle. Capture result and index on valid. The final row asserts done with valid. There is no output backpressure.

## Before buying a board

Next, export one real quantized layer and compare every output before and after requantization. Add a finite-bandwidth memory model, then attention with a growing KV cache. Compare complete token sequences with a fixed integer reference. Synthesize for the intended FPGA and inspect timing, DSP and memory use before estimating throughput. Simulation alone cannot establish clock speed, board power, physical memory mapping or tokens per second.
