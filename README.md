This is a fork of LMI4Boltz made for the absolute lowest end of the hardware spectrum.

With aggressive offloading and breaking down computations into smaller chunks, I managed to model a 1,845-token system on an old RTX 3050 with 6 GB of VRAM using Boltz-2. The run finished in about 6 hours - 5 hours 47 minutes measured after tested restart, with about 15-20 minutes running before saving a checkpoint.

It processes large pair, MSA, and attention tensors in smaller blocks, keeps selected intermediates in system RAM, and can move inactive model modules off the GPU between inference stages. It also adds optional CPU confidence scoring and checkpoint/resume support.

The [validation results](docs/validation.md) cover agreement with LMI4Boltz, recovery from both checkpoint stages, and a paired VRAM study. Disabling reduced-precision BF16 accumulation added no measurable peak VRAM on the 117–468-token test inputs.

Is it practical? Not really. But I did have a use case for it, so maybe you will too - not everyone has the hardware.

Compared against five Tamarind Bio Boltz-2 predictions, with a tetramer Cα RMSD of 0.61–0.77 Å after matching chains. The local MSA was capped at 512 sequences and subsampled to 256. The Tamarind MSA depth was reported as about 15,200, while the exported MSA counted 14,900 rows. The difference remains unresolved.

# The project is AI-written. I will try to compensate for it with testing, gradual commits, and extensive documentation.

## Inference optimizations

- **Triangle multiplication** packs projections in host RAM and reuses them on the GPU. With BF16 projections and a binary mask, it can transfer two tiles together while computing each at its original size. At 1,845 synthetic tokens on the RTX 3050, this [cache optimization](docs/validation.md#paired-bf16-tiles-for-triangle-multiplication) cut the combined BF16 time from 16.50 to 6.62 seconds. Peak GPU allocation per call fell from 984 to 929 MiB.
- **Triangle attention** reuses the key and value projections across query tiles and skips the mask addition when all tokens are valid. At the same size, the two BF16 attention calls together took 22.8% less time with no padding and 5.6% less time with three padded tokens. Peak GPU allocation stayed at about 885 MiB per call.

Both optimizations produced bit-for-bit matching outputs in the tested FP32 and BF16 cases. The timings cover isolated operators on synthetic inputs. See the [benchmark methods and results](docs/validation.md#tiled-triangle-multiplication-on-the-rtx-3050).


## RTX 3050 (6 GB) benchmarks

### End-to-end Boltz-2 inference

Both runs used the 1,845-token input with seed 193, one recycle, 20 diffusion steps, and one diffusion sample. Fused kernels and remote MSA generation were disabled. The fork used stage-aware offloading and CPU confidence heads. The parent repository ran out of VRAM at startup.

| Metric | Baseline | With triangle optimizations |
| --- | ---: | ---: |
| Wall time | 2 h 59 min 9 s | 45 min 35 s |
| Peak sampled GPU memory (device-wide) | 5,308 MiB | 4,812 MiB |

The optimized run was **3.93× as fast**. See the [end-to-end comparison](docs/validation.md#end-to-end-rtx-3050-benchmark).

### Triangle operator microbenchmarks

Synthetic FP32 inputs, batch size 1, 128 pair channels, TF32 disabled. GPU memory below is peak **PyTorch allocated** memory, not device-wide usage. `tri_out` / `tri_in` are outgoing/incoming triangle multiplication; `attn_start` / `attn_end` are starting-/ending-node triangle attention.

| Operator | Tokens | Reference GPU (MiB) | Tiled GPU (MiB) | Reference (s) | Tiled (s) | Parity | Max abs. error |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `tri_out` | 257 | 234.5 | 66.1 | 0.025 | 0.107 | pass (all) | 0 |
| `tri_in` | 257 | 234.5 | 66.1 | 0.024 | 0.107 | pass (all) | 0 |
| `attn_start` | 257 | 139.6 | 44.3 | 0.039 | 0.066 | pass (all) | 4.77e-07 |
| `attn_end` | 257 | 139.6 | 44.3 | 0.037 | 0.062 | pass (all) | 4.77e-07 |
| `tri_out` | 513 | 910.5 | 187.6 | 0.145 | 0.820 | pass (sampled) | 0 |
| `tri_in` | 513 | 910.5 | 187.6 | 0.142 | 0.824 | pass (sampled) | 0 |
| `attn_start` | 513 | 536.9 | 145.5 | 0.310 | 0.417 | pass (sampled) | 2.38e-07 |
| `attn_end` | 513 | 536.9 | 145.5 | 0.309 | 0.414 | pass (sampled) | 2.38e-07 |
| `tri_out` | 1,025 | 3,608.5 | 623.6 | 0.429 | 5.619 | pass (sampled) | 0 |
| `tri_in` | 1,025 | 3,608.5 | 623.6 | 0.432 | 5.610 | pass (sampled) | 0 |
| `attn_start` | 1,025 | 2,111.4 | 548.2 | 1.723 | 1.958 | pass (sampled) | 2.38e-07 |
| `attn_end` | 1,025 | 2,111.4 | 548.2 | 1.730 | 1.985 | pass (sampled) | 2.38e-07 |
| `tri_out` | 1,845 | OOM | 1,858.3 | n/a | 30.842 | Not compared | n/a |
| `tri_in` | 1,845 | OOM | 1,858.3 | n/a | 30.540 | Not compared | n/a |
| `attn_start` | 1,845 | OOM | 1,745.7 | n/a | 10.431 | Not compared | n/a |
| `attn_end` | 1,845 | OOM | 1,745.7 | n/a | 10.509 | Not compared | n/a |

Parity used `atol=rtol=1e-3`: every element at 257 tokens and 34,848 deterministic samples per operator at 513 and 1,025 tokens. All 12 comparable pairs passed. At 1,845 tokens, all four tiled operators completed and all four references ran out of memory, so parity was not measured at that size. The tiled operators were slower wherever both versions finished.
### CPU numerical checks

During development, we compared the tiled operators against untiled references on synthetic CPU inputs.

| Operator | CPU reference | FP32 max absolute difference | BF16 AMP max absolute difference |
| --- | --- | ---: | ---: |
| `tri_out` | Untiled triangle multiplication | 3.58e-7 | 0 |
| `tri_in` | Untiled triangle multiplication | 4.77e-7 | 0 |
| `attn_start` | Independent dense attention | 2.38e-7 | Not reported |
| `attn_end` | Independent dense attention | 2.38e-7 | Not reported |

Both triangle attention variants passed the CPU check, and all six reported triangle multiplication comparisons passed. These development checks are separate from the 1,845-token GPU sweep. They support numerical agreement on the tested CPU inputs, but do not establish parity at 1,845 tokens.

### Structural comparison with Tamarind Bio

We compared one local low-VRAM Boltz-2 prediction of a 1,845-token protein–ligand complex with five standard Boltz-2 samples from Tamarind Bio. The tetramer alignment used all 1,836 protein Cα atoms and tested all 24 chain assignments. Ligand RMSD was measured after protein alignment, allowing equivalent ligand atoms to swap, without independently fitting the ligand.

| Tamarind sample | Tetramer Cα RMSD (Å) | Mean per-chain Cα RMSD (Å) | Ligand heavy-atom RMSD (Å) | Protein PAE correlation |
| --- | ---: | ---: | ---: | ---: |
| 0 (top confidence) | 0.618 | 0.577 | 0.537 | 0.924 |
| 1 | 0.778 | 0.696 | 1.114 | 0.919 |
| 2 | 0.701 | 0.666 | 1.229 | 0.916 |
| 3 | 0.724 | 0.683 | 0.923 | 0.929 |
| 4 | 0.616 | 0.578 | 3.861 | 0.927 |

| Confidence metric | Local | Tamarind mean (5 samples) | Tamarind range |
| --- | ---: | ---: | ---: |
| Overall confidence | 0.9461 | 0.9467 | 0.9457–0.9472 |
| pTM | 0.9676 | 0.9687 | 0.9673–0.9696 |
| iPTM | 0.9644 | 0.9649 | 0.9632–0.9657 |
| Protein iPTM | 0.9654 | 0.9658 | 0.9641–0.9672 |
| Ligand iPTM | 0.8517 | 0.8459 | 0.7552–0.8825 |
| Complex pLDDT | 94.15 | 94.21 | 94.08–94.27 |
| Protein pLDDT | 94.32 | 94.43 | 94.39–94.46 |
| Ligand pLDDT | 60.33 | 49.27 | 30.53–55.41 |
| Complex PDE | 0.4235 | 0.4110 | 0.3947–0.4403 |

| Run setting | Local low-VRAM fork | Tamarind Bio |
| --- | --- | --- |
| GPU (VRAM capacity) | RTX 3050 (6 GB) | RTX 6000 Ada (48 GB) |
| Prediction time | ~5 h 47 min | 7 min 33 s |
| Seed / recycles | 193 / 3 | 193 / 3 |
| MSA depth | 512 rows; subsampled to 256 | 14,900 rows in exported MSA |
| Diffusion samples | 1 | 5 from one seeded run |

The local tetramer was within 0.78 Å Cα RMSD of all five Tamarind samples. Ligand RMSD was below 2 Å in four of five, including 0.54 Å against the top-confidence sample. This is structural agreement on one input, not a controlled equivalence or speed benchmark: the MSA, sample count, and hardware differed.

## Quick start for the 6 GB fork

```bash
git clone --branch lmi4boltz https://github.com/drbrownse-hub/lmi4boltz-6gbVRAM.git
cd lmi4boltz-6gbVRAM
python -m pip install .
LMI_BULK_RESIDENCY=1 LMI_BULK_CPU_HEADS=1 boltz predict examples/prot_no_msa.yaml --no_kernels
```

Use a CUDA-enabled PyTorch environment. The example uses a small public input and a local empty MSA. The 1,845-token benchmark used about 19 GiB of process memory, so plan for host RAM as well as VRAM. See [prediction settings](docs/prediction.md#6-gb-boltz-2-inference) for restart instructions and [validation](docs/validation.md) for the comparison procedure.

**Existing restart files may contain MSA credentials.** Keep legacy files private and rotate any credentials exposed by a shared copy. Format 2 omits CLI and environment credentials and checks the loaded model state. To continue a trusted format 1 run, use its original revision and environment. Only open restart files you created because deserialization uses pickle. Files already tracked by Git stay tracked even if they match an ignore rule.

## Parent LMI4Boltz documentation

# Low Memory Inference for Boltz (LMI4Boltz)

## Overview

LMI4Boltz is a fork of [`jwohlwend/boltz`](https://github.com/jwohlwend/boltz), an open-source re-implementation of AlphaFold3. LMI4Boltz enables efficient prediction of large molecular complexes on consumer-grade hardware by reducing VRAM requirements. The Boltz README can be viewed [here](README.orig.md).

## Motivation

While AlphaFold3 offers accurate and efficient molecular structure prediction, it has license conditions which restrict general purpose use. Boltz is an open source re-implementation but the VRAM utilisation can require high-end GPUs to model large complexes. LMI4Boltz addresses this by:
- Updating the pair representation in-place.
- Offloading infrequently used tensors to host memory.
- Maintaining the pair representation at reduced precision.
- Aggressively chunking memory-intensive operations.

This allows for:
- Significantly increasing the token size limit (100% for Boltz-1, 67% for Boltz-2).
- Neglible change in execution time.
- Near-exact reproduction of original outputs (small differences due to numerical precision).

## Result Plot

![LMI4Boltz plot](docs/lmi4boltz_plot.png)

Figure 1 (A) Execution time required to predict the structure of an increasing number of ubiquitin subunits using each of the Boltz-2 implementations (inset: lDDT of the PDB test set for LMI4Boltz compared with the original Boltz-2 implementation). (B) Maximum number of tokens able to be predicted before registering an out-of-memory error with 24GB VRAM. (C) Wall time required to predict the structure of 21 ubiquitin subunits (1596 tokens).

## Parent quick start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/tlitfin/lmi4boltz.git
   cd lmi4boltz
   ```

2. **Install dependencies:**
   ```bash
   pip install .[cuda]
   ```

3. **Run inference:**
   Run [boltz prediction](/docs/prediction.md) as usual with
   ```bash
   boltz predict <INPUT_PATH> --use_msa_server
   ```
> [!NOTE]
> PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is set internally by default unless manually specified. It can be disabled by running `export PYTORCH_CUDA_ALLOC_CONF=""`

## Options

Detailed prediction instructions are available [here](docs/prediction.md). LMI4Boltz additional parameters can be used to reduce peak memory utilization.

| **Option**                     | **Type**  | **Default** | **Description**                           |
|--------------------------------|-----------|-------------|-------------------------------------------|
| `--chunk_size_transition_z`    | `INTEGER` |    `None`   | Transition Z chunk size.                  |
| `--chunk_size_transition_msa`  | `INTEGER` |     `32`    | Transition MSA chunk size.                |
| `--chunk_size_tri_attn`        | `INTEGER` |    `128`    | Triangle attention chunk size.            |
| `--triangle_mult_gate_nchunks` | `INTEGER` |     `1`     | Triangle multiplication number of chunks. |
| `--chunk_size_outer_product`   | `INTEGER` |     `4`     | Outer product chunk size.                 |
| `--chunk_size_threshold`       | `INTEGER` |    `384`    | Maximum size before chunking.             |
| `--use_bfloat16`               | `FLAG`    |   `False`   | Whether to use bfloat16 for Boltz-1       |

## Attribution

This project is based on [`jwohlwend/boltz`](https://github.com/jwohlwend/boltz). All core model architecture and original code are credited to the original authors. This fork extends their work with low-memory inference optimizations.

## License

See [LICENSE](LICENSE) for details. Please respect the original license and citation requirements.
