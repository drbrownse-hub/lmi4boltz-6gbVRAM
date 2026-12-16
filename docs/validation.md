# Validating the 6 GB Boltz-2 fork

The reference is the LMI4Boltz parent at `ee32773bdd665ad98bd36688174d062397976a5f`. It predates the 21 changes in this fork. Compare source trees in separate Python processes with the same dependencies.

## Offline tests

Install the repository with its test extra, then run `python -m pytest -q -rs` from the checkout. The default suite collects without CUDA or network access. The inherited Boltz-1 regression needs trusted local copies of `boltz1_conf.ckpt` under `BOLTZ_CACHE` (defaults to `~/.boltz`) and `tests/data/ligand_regression_feats.pkl`. Pytest reports which optional asset is missing. Run the standalone CUDA microbenchmark with `python tests/benchmark_kernels.py`.

## Independent reference process

From the repository root in Bash, with the project environment active, extract the pinned source and verify both imports.

```bash
set -eo pipefail
fork_dir=$PWD
reference_dir=$(mktemp -d)
git archive ee32773bdd665ad98bd36688174d062397976a5f src | tar -x -C "$reference_dir"
for source_dir in "$reference_dir" "$fork_dir"; do
    PYTHONPATH="$source_dir/src" python - "$source_dir" <<'PY'
import sys
from pathlib import Path
import boltz.main

expected = Path(sys.argv[1]).resolve() / "src/boltz/main.py"
assert Path(boltz.main.__file__).resolve() == expected
print(expected)
PY
    PYTHONPATH="$source_dir/src" python -m boltz.main predict --help
done
```

## CUDA comparison and restart gate

Use one CUDA GPU and a public fixture that fits both revisions. Start with `examples/prot_no_msa.yaml`, seed 193, one recycle, 20 diffusion steps, one sample and fused kernels disabled. Use one pre-populated model cache and no MSA server. Use fresh output directories for each case. Preserve the output directory from the interrupted run when resuming.

| Case | Source and settings |
| --- | --- |
| Parent repeatability | Run the pinned parent twice with identical inputs and arguments |
| GPU confidence | Run the fork with `LMI_BULK_RESIDENCY=1` and GPU confidence heads |
| Uninterrupted control | Run the fork with residency, `LMI_BULK_CPU_HEADS=1` and a fresh `LMI_CKPT_DIR` |
| Trunk restart | Repeat the control in its own directory. Stop the disposable process immediately after a completed intermediate layer save and before a sample save. Set `LMI_CKPT_RESUME=1` and run the same prediction. |
| Sample restart | Repeat the control in a different directory. Stop just after the sample save. Set `LMI_CKPT_RESUME=1` and run the same prediction. |

Use the same arguments in every case except for output locations. Request `--write_full_pae --write_full_pde` and save stdout and stderr. Record the SHA-256 of the checkpoint file and hash tensor keys, shapes, dtypes and contents from the incoming model batch before inference mutates it. Require the batch digest to match across all runs. Record the Git revision, precision, seed, CUDA and driver versions, GPU, host memory, runtime, sampled GPU usage, host RSS and checkpoint startup cost.

Check the parent repeats first. Record comparison bounds and their justification before reviewing the fork's results. Compare matching atom coordinates after rigid alignment and compare the pLDDT, PAE and PDE arrays and confidence JSON, including pTM, iPTM and available chain scores. Check that the expected model was written and that no prediction was skipped. For each restart, verify the loaded stage in the log and compare outputs to the uninterrupted control. The trunk log must show the expected next layer. The sample restart must proceed to confidence without resampling. Record unavailable biological metrics for the chosen fixture separately.

The initial remediation suite passed 28 CPU tests and skipped three legacy tests because the local Boltz-1 checkpoint was missing. Both source trees passed the import and CLI help checks. The import assertion also rejected a deliberate reference-path mismatch.

## RTX 3050 validation results

The final suite passed on the 117-token `prot_no_msa` fixture with one
recycle, 20 diffusion steps, one sample and seed 193. The GPU had 6 GB of
VRAM, with NVIDIA driver 580.178.04, PyTorch 2.15.0+cu132, CUDA 13.2 and
Lightning 2.5.0. The fork inference source is recorded in `a728e7f`.
All nine prediction processes saw identical input batches.
The SHA-256 of the weights file was
`090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`.

| Comparison | Aligned atom RMSD (Å) | Max pLDDT difference | Max PAE difference (Å) | Max PDE difference (Å) |
| --- | ---: | ---: | ---: | ---: |
| Parent vs. repeated parent | 0 at PDB precision | 0 | 0 | 0 |
| Parent vs. fork with GPU heads | 0.00133 | 0.000951 | 0.1538 | 0.06916 |
| Parent vs. fork with matched BF16 accumulation | 0.00133 | 0.000951 | 0.1538 | 0.06916 |
| Fork GPU vs. CPU heads | 0 at PDB precision | 0.00159 | 0.00206 | 0.00232 |
| Uninterrupted fork vs. trunk restart | 0 at PDB precision | 0 | 0 | 0 |
| Uninterrupted fork vs. sample restart | 0 at PDB precision | 0 | 0 | 0 |

All confidence JSON comparisons passed. The trunk restart resumed at layer
2 of the first recycle. The sample restart proceeded to confidence without
resampling. The uninterrupted fork with CPU heads took 19.7 seconds. Peak
sampled device memory was 2,040 MiB, peak process RSS was 5.65 GiB and
checkpoint startup took 0.58 seconds. The Quick Start made a prediction
from a fresh copy of the source using the pre-populated model cache.
An offline build and installation from the same source succeeded and the
installed `boltz predict --help` entry point ran from an empty directory.

The validation covers the small public fixture. It does not update the
prior 1,845-token benchmark in the README or establish parity on that input.

### Earlier attempts and precision diagnosis

The first validation attempt on the RTX 3050 reached Lightning's device setup
for the pinned parent and ran out of VRAM before the first prediction batch.
Another compute process held about 4.68 GiB. This attempt produced no comparison
or restart results. Check free VRAM and active compute processes before repeating
the CUDA suite.

With the GPU available, both parent predictions completed and agreed to PDB
coordinate precision, with identical confidence outputs. The first fork run
exposed a missing `os` import in the checkpoint configuration path, which was
fixed before the next attempt.

The corrected eight-run suite completed on the RTX 3050 with PyTorch
2.15.0+cu132 and CUDA 13.2. All eight incoming batch digests matched.

| Comparison | Aligned atom RMSD (Å) | Max pLDDT difference | Max PAE difference (Å) | Max PDE difference (Å) | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Parent vs. repeated parent | 0 at PDB precision | 0 | 0 | 0 | Passed |
| Parent vs. fork with GPU heads | 0.5894 | 0.03681 | 2.4952 | 1.8163 | Failed |
| Fork GPU vs. CPU heads | 0 at PDB precision | 0.00111 | 0.00086 | 0.00055 | Passed |
| Uninterrupted fork vs. trunk restart | 0 at PDB precision | 0 | 0 | 0 | Passed |
| Uninterrupted fork vs. sample restart | 0 at PDB precision | 0 | 0 | 0 | Passed |

The predeclared parent-to-fork bounds were 0.35 Å for aligned atom RMSD
and 1.0 Å for maximum PAE and PDE differences. The parent-to-fork comparison
exceeded all three before the precision correction. The uninterrupted fork with CPU heads took 20.2 seconds with
2,649 MiB peak sampled GPU usage, 5.65 GiB process RSS and 0.58 seconds of
checkpoint startup overhead on this fixture.

On the 117-token fixture, the input embedding and first MSA block input
matched exactly. The first MSA module output differed. Sampler CUDA RNG state
and starting coordinates also matched. With `LMI_BULK_ROWS=0`, or with row
blocks large enough to hold the whole fixture in the diagnostic run, all
captured tensors and final metrics matched. The first MSA pair-weighted
averaging operation showed a tile-dependent BF16 projection difference of
up to 0.0625 before softmax. Disabling reduced-precision BF16 accumulation
matched the dense projection in that operator probe. A trial change to this
projection alone still failed the full prediction comparison and was removed.

On the same fixture, disabling reduced-precision accumulation just during
MSA pair-weighted averaging restored matching trunk outputs. The final
prediction passed the bounds with 0.0783 Å aligned RMSD, 0.5834 Å maximum
PAE difference and 0.3421 Å maximum PDE difference. Disabling it throughout
the fork prediction reduced these differences to 0.00133 Å, 0.1538 Å and
0.0692 Å respectively with the same tiling settings. The CLI now applies
that policy.

## VRAM impact of the BF16 accumulation change

The initial 117-token diagnostic reported a 240 MiB difference in sampled
device-wide VRAM. A controlled rerun on the same RTX 3050 measured CUDA
allocator peaks and sampled NVIDIA's per-process counter about every 36 ms.
The reduced-precision setting was the only change within each pair. The
input batch hashes matched, and NVIDIA reported no competing compute process.
The sweep used one MSA row, one trunk pass, four diffusion steps, one sample,
stage-aware residency and GPU confidence heads. Each run used a fresh process.

| Tokens | Peak allocated (MiB) | Peak reserved (MiB) | Peak sampled process (MiB) | Change in all three counters with the fix (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 117 | 1,942.476 | 1,954 | 2,042 | 0 |
| 234 | 1,964.756 | 1,972 | 2,060 | 0 |
| 351 | 1,999.984 | 2,012 | 2,100 | 0 |
| 468 | 2,048.152 | 2,052 | 2,140 | 0 |

The separate 117-token rerun with the original one recycle and 20 steps
also gave identical peaks. Lightning's model and batch transfer set the
overall peak in both cases. MSA, Pairformer, diffusion and confidence
allocator peaks matched within each pair. The retained allocator traces
also recorded the same cuBLAS workspace allocation sizes and counts for
both settings. The sampler catches the initial period above 2,000 MiB
over roughly 286 ms. Resampling the trace at 500 ms missed that window
for about 36% of sample offsets. The older device-wide samples cannot
identify the cause or timing of their 240 MiB gap.

These runs show no extra VRAM growing with token count from the precision
change. They do not measure deep MSAs or the 1,845-token workload near the
card's capacity.

## Tiled triangle multiplication on the RTX 3050

The December 10 run spent 10,044 of 10,749 seconds in the trunk. Its phase
log groups several operations together. To isolate triangle multiplication,
we compared the tiled implementation from `5283c1b` with the optimized
version on identical synthetic inputs.

The optimized version stores the shared dimension contiguously when it
writes the projections to host RAM. It keeps the wider tile on the GPU
while streaming the narrower tiles. In paired 257-token FP32 traces of
outgoing multiplication, host-to-GPU copies fell from 322.5 to 193.5 MiB
at about 12.4 GB/s in both cases. GPU direct-copy kernels took 2.0 ms,
down from 23.0 ms. With 32 × 64 tiles at 1,845 tokens, the loop reads
one projection once and the other 29 times instead of 58. That gives
48.7 GiB of uploads per call, down from 95.8 GiB by calculation.

| Tokens | Precision | Outgoing (s), before → after | Incoming (s), before → after | Peak allocated per call (MiB), before → after |
| ---: | --- | ---: | ---: | ---: |
| 257 | FP32 | 0.104 → 0.070 | 0.104 → 0.069 | 66.1 → 54.1 |
| 257 | BF16 | 0.094 → 0.066 | 0.094 → 0.067 | 49.5 → 43.5 |
| 513 | FP32 | 0.759 → 0.330 | 0.764 → 0.335 | 187.6 → 163.5 |
| 513 | BF16 | 0.666 → 0.316 | 0.671 → 0.314 | 123.1 → 111.1 |
| 1,025 | FP32 | 5.610 → 1.846 | 5.742 → 1.859 | 623.6 → 575.6 |
| 1,025 | BF16 | 4.983 → 1.727 | 4.903 → 1.735 | 365.6 → 341.6 |
| 1,845 | FP32 | 29.611 → 8.817 | 29.533 → 8.854 | 1,858.3 → 1,771.4 |
| 1,845 | BF16 | 28.387 → 8.214 | 29.083 → 8.477 | 1,027.3 → 984.1 |

The comparison used PyTorch 2.15.0+cu132, seed 193, batch size one,
128 channels, eight projection rows and a mask over the last three
tokens. TF32 and reduced-precision BF16 accumulation were disabled.
BF16 cases used BF16 inputs and CUDA autocast. Times include projection,
transfers and the residual update, with CUDA synchronized at both ends.
The first two sizes report medians of three alternating trials. The two
larger sizes use one trial per implementation. Peaks include the input
and report PyTorch allocations.

The complete outputs matched byte for byte in both directions and
precisions, including extra checks at 256 and 512 tokens. These results
compare two tiled implementations.

## Tiled triangle attention on the RTX 3050

At 1,845 tokens, eight query tiles share one set of key and value
projections per anchor row. Query projections retain their original
tile sizes. When every entry of the mask equals one, eager execution
also skips adding a zero bias to every attention score. The mask check
synchronizes once per operator. During compilation or CUDA graph capture,
the operator applies the mask directly.

The table sums the median times for starting-node and ending-node
attention. Each implementation ran twice per direction in alternating
order against the tiled code from `5283c1b`. The padded cases masked
the last three tokens along both axes.

| Tokens | Precision | Padding | Before (s) | After (s) | Time saved |
| ---: | --- | --- | ---: | ---: | ---: |
| 1,025 | FP32 | None | 3.694 | 2.938 | 20.5% |
| 1,025 | FP32 | 3 tokens | 3.701 | 3.441 | 7.0% |
| 1,025 | BF16 | None | 2.149 | 1.681 | 21.8% |
| 1,025 | BF16 | 3 tokens | 2.172 | 2.039 | 6.1% |
| 1,845 | FP32 | None | 20.562 | 16.307 | 20.7% |
| 1,845 | FP32 | 3 tokens | 20.555 | 19.022 | 7.5% |
| 1,845 | BF16 | None | 10.837 | 8.364 | 22.8% |
| 1,845 | BF16 | 3 tokens | 10.839 | 10.233 | 5.6% |

The synthetic inputs used seed 193, batch size one, 128 channels and
four heads. The tile sizes were one anchor row, 256 queries and eight
bias rows. PyTorch 2.15.0+cu132 ran with TF32 and reduced-precision BF16
accumulation disabled. BF16 cases used BF16 inputs and CUDA autocast.
CUDA synchronization bracketed each call. At 1,845 tokens, peak PyTorch
allocation per call stayed within 0.01 MiB of baseline at 884.8 MiB
for BF16 and 1,746.0 MiB for FP32, including both sets of weights.

Complete outputs matched byte for byte in all 40 combinations of size
(256, 257, 513, 1,025 and 1,845), direction, precision and padding.
The three smaller sizes used three trials each. These timings cover
the isolated attention operators.

## Paired BF16 tiles for triangle multiplication

The baseline here is the packed FP32 host cache from `e204619`. During
eager CUDA autocast, a binary mask preserves the values of BF16 projections.
The operator can therefore store them in BF16 and transfer two adjacent
tiles together. Each contraction still uses the configured tile size.
Fractional masks and FP32 projections keep the FP32 cache.

| Tokens | Baseline (s) | Paired BF16 (s) | Speedup | Peak allocated per call (MiB), before → after |
| ---: | ---: | ---: | ---: | ---: |
| 513 | 0.6371 | 0.3581 | 1.78× | 111.1 → 97.6 |
| 1,025 | 3.5161 | 1.6465 | 2.14× | 341.6 → 312.1 |
| 1,845 | 16.5033 | 6.6219 | 2.49× | 984.1 → 928.9 |

Times sum the outgoing and incoming medians from three alternating trials
per implementation and direction. Each timed call included the mask check,
projection, transfers and residual update, with CUDA synchronized at both
ends. The RTX 3050 ran PyTorch 2.15.0+cu132 with BF16 inputs and autocast,
TF32 and reduced-precision BF16 accumulation disabled, seed 193, batch size
one, 128 channels and the last three tokens masked. All outputs matched
the baseline byte for byte.

At 1,845 tokens with eight projection rows and 32 × 64 compute tiles,
the number of passes over the streamed operand falls from 29 to 15.
Including one pass over the cached operand, calculated host-to-GPU
traffic falls from 48.7 to 13.0 GiB per multiplication. The two host
projection buffers together shrink from 3.25 to 1.62 GiB.

## End-to-end RTX 3050 benchmark

Both runs used the same 1,845-token input, model weights, seed 193,
one recycle, 20 diffusion steps, one sample and BF16 autocast. Both
used stage-aware offloading and CPU confidence heads with fused kernels
disabled. The baseline ran at `0cf590e`. The December 15 rerun used
`9ab5a72` plus the triangle optimization patch. The comparison measures
the combined changes since the baseline.

| Metric | Baseline | Optimized |
| --- | ---: | ---: |
| Wall time | 10,748.76 s | 2,735.07 s |
| Trunk time | 10,044.34 s | 2,487.04 s |
| Peak sampled device memory | 5,308 MiB | 4,812 MiB |

The wall-time speedup was 3.93×. GPU memory was sampled approximately
once per second and covers all allocations on the device.

## Grouped BF16 attention queries on the RTX 3050

At 1,845 tokens, the default CUDA BF16 path now processes each anchor
row in groups of 1,024, 768 and 53 queries. This reduces the number of
query blocks across both attention directions from 29,520 to 11,070.
Each query still attends to every key. Keeping the last partial tile
separate avoids a rounding difference observed when processing all
1,025 queries in a single block.

| Padding | 256 queries per tile (s) | Grouped queries (s) | Time saved |
| --- | ---: | ---: | ---: |
| None | 8.31 | 6.77 | 18.6% |
| 3 tokens | 10.24 | 8.62 | 15.8% |

These are sums of the starting-node and ending-node medians from two
alternating trials per implementation and direction. The comparison used
the tiled attention code from `a92abde`, seed 193, batch size one, 128
channels, four heads, BF16 inputs and CUDA autocast. TF32 and reduced-
precision BF16 accumulation were disabled. CUDA synchronization bracketed
each call. The padded case masked the final three tokens on both axes.

Complete outputs matched byte for byte in both directions with and
without padding. Peak PyTorch allocation per call, including the input,
rose from 884.5 to 901.7 MiB. The earlier 45 min 35 s full prediction
used 256-query tiles.

A single synthetic Pairformer layer at 1,845 tokens took 17.74 s with
the previous code and 16.04 s with grouped queries. Both output tensors
matched byte for byte. Peak allocation for the layer was 945.7 MiB in
both runs. This check used one unpadded input and ran the previous code
first, with one trial per version.

## Reusing BF16 inputs in chunked transitions on the RTX 3050

During CUDA BF16 inference, layer normalization produces an FP32 tensor.
The chunked transition now converts that tensor to BF16 once and reuses it
for both input projections in every hidden-channel chunk. This also applies
to chunked MSA transitions. The matrix shapes and the order of addition
stay the same.

For a block of eight rows at 1,845 tokens, the profiler recorded 65
input-sized conversions before and two after. These counts include
the conversion to FP32 for normalization. Both versions performed 64
input matrix multiplications and 32 output matrix multiplications.

| Tokens | Previous pair transition (s) | Reused BF16 input (s) | Peak allocated (MiB), before → after |
| ---: | ---: | ---: | ---: |
| 513 | 0.209 | 0.137 | 79.0 → 77.8 |
| 1,025 | 0.834 | 0.501 | 275.6 → 271.6 |
| 1,845 | 2.622 | 1.503 | 857.4 → 852.9 |

Times are medians of three alternating trials per version, with CUDA
synchronization around the complete residual update. Peaks are the
largest PyTorch allocations observed across the trials, including the
input. The synthetic inputs used seed 193, batch size one, 128 channels,
512 hidden channels, eight rows per block and a hidden chunk size of 16.
PyTorch 2.15.0+cu132 ran with BF16 inputs and autocast, TF32 disabled
and reduced-precision BF16 accumulation disabled. All three sizes matched
byte for byte.

With grouped queries and aligned keys enabled in both runs, a complete
synthetic 1,845-token Pairformer layer took 15.87 s before and 14.46 s
after. Both output tensors matched byte for byte. Peak allocation was
945.7 MiB in each run. This layer check used one trial per version, with
the previous code first.
