# EdgeForge 0.2 | TinyStories co-simulation

Run a complete trained five-layer transformer with the original EdgeForge projection accelerator and a parity-protected KV store. This is a hybrid simulator for research. Only the integer tiles and hot cache are hardware RTL.

## Recorded simulation results

The [Linux run log](RESULTS.txt) covers 512 decoding steps and 262,144 logits. The largest absolute difference from the independent quantized NumPy reference was 3.20 × 10⁻¹⁴. After one injected single-bit error, a full replay reproduced the fault-free logits byte for byte. These tests cover a single simulated device. They do not measure energy usage or resilience to network outages.

## Mac quick start

Install Apple Command Line Tools if needed with `xcode-select --install`. Install [Homebrew](https://brew.sh) if needed. Clone this repository into a path without spaces and open Terminal in its root folder. Use a current Python 3 (3.11–3.13 recommended).

```bash
brew install verilator python
bash run.sh
```

The runner builds in the project directory, creates a local .venv, installs NumPy there if missing and downloads two public files from [Karpathy's tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K). It checks SHA-256 before use. Weights and tokenizer are not redistributed. The first run needs internet access. Expect three projection PASS lines, a logit PASS, one intentional parity error followed by a successful replay and a final PASS. Logs go to local-results.log. For a shorter test use `STEPS=64 bash run.sh`. Avoid concurrent runs in the same folder. Run `make clean` after switching toolchains.

The optional GitHub Actions workflow runs manually on macOS. Neither the workflow nor a native Mac was used for the included Linux measurements.

## What runs where

| Phase | Verilator hardware | Host simulation |
|---|---|---|
| 2 | 16 × 32 signed INT4 by INT8 tiles, 8 lanes, signed 32-bit sums | Per-row symmetric weights, dynamic activation scales, zero padding, accumulation of partial sums, rescaling |
| 3 | 4096 × 64-bit KV memory with parity | RoPE, eight query heads sharing four KV heads, causal softmax, attention and cache addressing |
| 4 | All Q/K/V, output, SwiGLU linear projections and vocabulary head use RTL tiles | Embedding lookup, RMSNorm, residuals, activation functions, greedy generation and sequencing |
| 5 | Ring storage for up to 12 recent positions in each of 5 layers | Budget-driven eviction, simulated cold store, row traffic counters |
| 6 | One-bit fault injection and per-word odd-error detection | Discard partial file and regenerate from beginning once |

The [llama2.c](https://github.com/karpathy/llama2.c) stories260K checkpoint has width 64, hidden dimension 172, vocabulary 512 and maximum sequence length 512. This is a different model from kev-gpt. The driver reads the original embedding table and uses a quantized copy for its tied classifier. Weights use −7 through 7 and activations use −127 through 127. Round halves away from zero. Host floating operations and cached keys and values use double precision. The little-endian binary format is suitable for Apple silicon and x86 Linux.

## Reading the results

The deterministic test starts from BOS, generates exactly STEPS positions (including continuation past EOS for stress testing), and compares every logit against an independent NumPy causal forward pass over the generated prefix. The oracle uses no cache and quantizes from the source weights independently. Acceptance requires finite values, maximum absolute error at most 1e-8 and identical greedy IDs. The unquantized comparison uses the same prefixes, not a separately generated story. Agreement measures a precision tradeoff, not language quality. Generated text can be incoherent.

Windows 8 and 2 are fixed budgets. Window 0 alternates between 12 and 3 recent rows per layer every 16 positions to simulate changing memory pressure. Old rows remain accessible without truncation. After expansion only new rows refill freed capacity. This is a simulated policy, not a measured speedup. Hot reads include evictions. Cold memory is unbounded host RAM. The fault run flips bit 40 in a key word in the third layer halfway through decoding. The simulator requires exactly one replay and byte-identical logits across all variants. Parity cannot detect all even-bit faults. Cold memory, model weights, compute faults and persistent failures are outside this test.

## Development

- `make test` runs the original synthetic projection suite described in PROJECTION.md.
- `make full` runs 64 positions by default with an existing Python/NumPy environment. Override with `STEPS=512 make full`.
- `sim/story.cpp` uses Verilated hardware and writes run.bin as position-major little-endian doubles. `sim/verify.py` handles model validation, comparisons and decoding.
- See RESULTS.txt for recorded tests. Tick counts cover driven clock edges only. Combinational reads, CPU arithmetic and external transfers have no modeled timing. Do not infer tokens per second, board fit or energy use.

Before FPGA synthesis, implement a clocked attention pipeline, fixed-point normalization and nonlinearities, a memory controller with backpressure, and hardware replay control. Compare each replacement to the oracle. No FPGA, vendor tools or cloud GPU are required for these tests.
