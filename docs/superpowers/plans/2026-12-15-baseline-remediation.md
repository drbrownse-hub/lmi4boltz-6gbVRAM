# Boltz-2 baseline remediation implementation plan

> **For agentic workers** — Use `superpowers:executing-plans` to implement this plan task by task. Check each box only after verifying the result.

**Goal** — Resolve the five findings from the review of `a62c2ca` before starting performance or feature work.

**Architecture** — Keep the current inference defaults. Bind restart files to the loaded model and explicit, nonsecret settings. Compare the fork with a pinned copy of its parent in separate processes so unconditional code changes cannot contaminate the reference.

**Tech stack** — Python 3.10–3.12, PyTorch, Lightning, pytest, Git and one CUDA GPU for hardware checks. Use the existing test extra.

**Spec** — The five review findings are recorded below. [README](../../../README.md) describes the reported baseline. The proposed roadmap is available via `git show origin/docs/ulv-development-roadmap:docs/ulv-development.md`. Its pre-import status is historical.

## Global constraints

- Work in order. Each numbered task is a separate reviewable change. Keep performance tuning, new hardware support and unrelated refactoring out of this work.
- Preserve the weights, full processed input, MSA, seed, recycles, sampling and precision in each paired comparison. Report a failed run or OOM as such.
- Keep private inputs, raw checkpoints, credentials, weights and prediction files outside Git. Only commit synthetic tests and sanitized evidence.
- Use `PYTHONPATH=src` for local tests. Run long or uncertain local workloads through the repository's detached job workflow. Record pending jobs as pending.
- A failed required check blocks the next phase. Fix the smallest demonstrated cause and rerun that check. Never relax tolerances after seeing a failure without a documented review.

## 1. Stop credentials entering restart files

**Files** — `src/boltz/model/layers/lmi_checkpoint.py`, `src/boltz/main.py`, `src/boltz/model/models/boltz2.py`, new `tests/test_lmi_checkpoint.py`, `.gitignore` and `README.md`.

**Immediate precaution** — Treat existing `trunk.pt` and `sample.pt` files as sensitive. Keep them private. If any were shared, identify exposed credentials and rotate them. Do not upload, delete or rewrite old runs. Only load trusted local files because the loader uses pickle. The existing format and identity checks run after deserialization. They cannot establish that a file is safe to open.

- [ ] Reproduce the leak with synthetic data in `tmp_path`. Exercise the real `start`, `save_layer` and `save_sample` calls with a tiny evaluation model, gradients off and mocked single-GPU checks. Use fake values only. Test both CLI spellings and an unrelated prefixed variable.

```python
monkeypatch.setattr(sys, "argv", ["boltz", "predict", "--api_key_value=FAKE_KEY_47",
                                  "--msa_server_password", "FAKE_CLI_47"])
monkeypatch.setenv("BOLTZ_MSA_PASSWORD", "FAKE_ENV_47")
monkeypatch.setenv("BOLTZ_FUTURE_SECRET", "FAKE_OTHER_47")
# After writing both files, inspect their bytes and the captured log.
for path in (session.trunk_path, session.sample_path):
    assert b"FAKE_" not in path.read_bytes()
assert "FAKE_" not in capsys.readouterr().out
```

- [ ] Run `PYTHONPATH=src python -m pytest -q tests/test_lmi_checkpoint.py -k secret`. Confirm the failure comes from serialized markers. Use a temporary dummy weights file for the pre-fix test. Run the file directly via pytest until collection is repaired in task 3.
- [ ] Remove raw `sys.argv` and prefix-based environment capture. Extend the existing configuration passed to `start` with the effective seed, diffusion settings including step scale, steering settings and effective kernel flag. Pass explicit values from the prediction call. Preserve existing feature, code, runtime, recycling, sample and chunk checks. Exclude credentials, paths, output options and arbitrary dictionaries.
- [ ] In `lmi_checkpoint.py` define `MEMORY_KEYS` from the exact names below, using the indicated prefixes. Persist only validated numeric settings. Keep the existing code-change override limited to source and memory settings.

```text
BOLTZ_     REL_POS_ROWS CONTACT_ROWS RECYCLE_ROWS TEMPLATE_ROWS TEMPLATE_AGG_ROWS
           TRANSITION_ROWS TRANSITION_MIN_TOKENS TRI_MIN_TOKENS TRI_PROJECT_ROWS
           TRI_ROWS TRI_COLS TRI_ATTN_MIN_TOKENS TRI_ATTN_ROWS TRI_ATTN_QUERIES
           TRI_ATTN_BIAS_ROWS
LMI_BULK_  ROWS MSA_SEQS OPM_COLS ATTN_ROWS MAP_ROWS ATOM_WINDOWS RESIDENCY CPU_HEADS
```

- [ ] Release tasks 1 and 2 together under format 2. Reject format 1 with a clear message before restoring tensors or RNG. Preserve old files and explain how to finish a trusted legacy run in its original environment. Add ignore rules for `trunk.pt`, `sample.pt` and their `.tmp` files. Document that ignoring files cannot protect already tracked copies.
- [ ] Rerun the secret test. Verify changing only credentials permits resume, changing seed or step scale refuses resume, and rejected loads neither print secrets nor overwrite files. Commit checkpoint privacy changes after these checks pass.

## 2. Verify the weights actually used

**Files** — `src/boltz/model/layers/lmi_checkpoint.py`, `tests/test_lmi_checkpoint.py` and the checkpoint section in `README.md`.

**Decision** — Reuse `feat_hash` on the loaded model's named tensors. It already hashes names, shapes, dtypes and contents on the host. This covers default, custom and programmatically loaded weights without relying on a second filename.

- [ ] Add a test with a tiny module. Save a restart, change a parameter while keeping the same dummy `LMI_CKPT_WEIGHTS` path and verify resume fails. Repeat with a persistent buffer and with `LMI_CKPT_ALLOW_CODE_CHANGE=1`. Confirm the current file-based check misses the change.

```python
before = ck.feat_hash(model.state_dict())
with torch.no_grad():
    next(model.parameters()).view(-1)[0].add_(1)
assert ck.feat_hash(model.state_dict()) != before
```

- [ ] Inside `start`, after the existing early return and eligibility checks, replace the external weight-file hash with `identity["weights"] = feat_hash(model.state_dict())`. Remove the requirement for `LMI_CKPT_WEIGHTS`. Document its retirement. Keep the source hashing helper. Reject unsupported non-tensor state explicitly if present. Avoid building a second full host copy.
- [ ] Run `PYTHONPATH=src python -m pytest -q tests/test_lmi_checkpoint.py`. Require successful resume with identical reloaded tensors, no environment path and unchanged features. Require rejection for changed tensors, input or configuration even with the override. Verify the disabled path performs no model hash.
- [ ] Check that a simulated write failure leaves the previous checkpoint readable. Verify atomic replacement, layer counts, next-layer index, sample-stage priority and CPU RNG restoration. Commit the weight and restart tests. Record checkpoint startup cost during task 6.

## 3. Make the test suite safe to collect and meaningful

**Files** — `tests/test_regression.py`, `tests/test_kernels.py`, `tests/model/layers/test_outer_product_mean.py`, `tests/model/layers/test_triangle_attention.py`.

- [ ] Run `PYTHONPATH=src python -m pytest --collect-only -q` on a CPU-only test environment. Record the stale imports and import-time GPU benchmark. Inspect `tests/test_kernels.py` first on GPU hosts to avoid launching the benchmark through collection.
- [ ] Move the standalone benchmark with `git mv tests/test_kernels.py tests/benchmark_kernels.py`. Leave `tests/profiling.py` alongside it. Verify any existing launcher uses the new name.
- [ ] Import `Boltz1` from `boltz.model.models.boltz1`. Replace removed `MODEL_URL` and implicit network downloads with the existing local `boltz1_conf.ckpt` cache and trusted `tests/data/ligand_regression_feats.pkl`. Skip with a specific reason only if these optional assets are absent. Run all three legacy checks when available and report skips separately.
- [ ] Replace both all-zero masks with deterministic valid and padded entries. Use evaluation mode and scope gradient changes to each test. Check masks before both forward calls.

```python
mask = torch.ones(B, S, N)  # Outer product mean
mask[:, ::2, -3:] = 0
assert mask.any() and (mask == 0).any()

valid = torch.arange(N) < N - 3  # Triangle attention
mask = (valid[:, None] & valid[None, :]).float().expand(B, -1, -1)
assert mask.any() and (mask == 0).any()
```

- [ ] Repeat collection and run `PYTHONPATH=src python -m pytest -q -rs -m "not slow and not regression"`. Require offline collection, no implicit GPU work, and passing layer tests. Commit the harness repair.

## 4. Preserve an independent reference

**Files** — New `docs/validation.md`. Use the existing `src/boltz/main.py` entry point from each revision. No model switch is required.

- [ ] Verify the parent of the fork-specific series with `git merge-base --is-ancestor ee32773 a62c2ca`. Record the parent as LMI4Boltz, distinct from original Boltz and the earlier Tamarind comparison.
- [ ] Document and smoke-test this reference selection from the repository root in a fresh shell. Use a fresh directory, a separate Python process per revision and separate output directories.

```bash
set -eo pipefail
base=ee32773bdd665ad98bd36688174d062397976a5f
ref=$(mktemp -d)
git archive "$base" src | tar -x -C "$ref"
for tree in "$ref" "$PWD"; do
  PYTHONPATH="$tree/src" python - "$tree" <<'PY'
import sys
from pathlib import Path
import boltz.main
assert Path(boltz.main.__file__).resolve() == Path(sys.argv[1]).resolve() / "src/boltz/main.py"
PY
  PYTHONPATH="$tree/src" python -m boltz.main predict --help
done
```

- [ ] Verify the parent lacks `src/boltz/model/layers/lmi_checkpoint.py` and the fork contains it. Deliberately point the reference import at the fork once and require the path assertion to fail. If history is shallow, obtain the exact commit before continuing.
- [ ] Record revision, imported path, dependency versions, hardware, precision, seed, model file digest, processed tensor digest and effective run settings. Strip private paths before publication. Commit the verified comparison procedure.

## 5. Turn numerical checks into regressions

**Files** — New `tests/model/layers/test_lmi_pairformer.py`, `tests/model/layers/test_lmi_bulk.py` and `docs/validation.md`. Exercise the fork's actual helper calls. Change production code only for demonstrated failures.

- [ ] Add this FP32 test in `test_lmi_pairformer.py`. Force uneven tiles on the small case. Cover the default 128-token boundary separately at 127, 128 and 129. Confirm the tiled functions are actually called using spies on the aliases in `pairformer.py`.

```python
import pytest
import torch
from boltz.model.layers.pairformer import PairformerLayer

@pytest.mark.parametrize("n", [37, 129])
@torch.no_grad()
def test_pairformer_tiles(monkeypatch, n):
    torch.manual_seed(177)
    layer = PairformerLayer(32, 16, num_heads=4, pairwise_head_width=8,
                            pairwise_num_heads=2, v2=True).eval()
    for p in layer.parameters():
        if p.ndim > 1:
            p.normal_(0, 0.12)
    s, z = torch.randn(1, n, 32), torch.randn(1, n, n, 16)
    m = torch.ones(1, n)
    m[:, -3:] = 0
    pair = m[:, :, None] * m[:, None, :]
    def run(enabled):
        for key in ("TRI_MIN_TOKENS", "TRI_ATTN_MIN_TOKENS", "TRANSITION_MIN_TOKENS"):
            monkeypatch.setenv("BOLTZ_" + key, str(min(n, 128) if enabled else 0))
        monkeypatch.setenv("LMI_BULK_ROWS", "8" if enabled else "0")
        monkeypatch.setenv("BOLTZ_TRI_COLS", "16")
        monkeypatch.setenv("BOLTZ_TRI_ATTN_QUERIES", "13")
        return layer(s.clone(), z.clone(), m, pair, chunk_size_tri_attn=8)
    for expected, actual in zip(run(False), run(True)):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
```

- [ ] Add direct checks for incoming and outgoing multiplication and both attention orientations. Use separate input clones and compare the entire residual against `z + module(z, mask=pair)`. Randomize final projections so a no-op cannot pass. Run FP32 and supported BF16 autocast cases separately. Record reference repeatability before setting BF16 bounds.
- [ ] Exercise the streamed MSA path with 65 rows, mixed masks and both head modes. Compare against the original modules with identical weights. Add the following residual checks inside a no-gradient test using evaluation modules and nonzero projections.

```python
from boltz.model.layers import lmi_bulk_helpers as bulk
from boltz.model.layers.outer_product_mean import OuterProductMean
from boltz.model.layers.pair_averaging import PairWeightedAveraging

torch.manual_seed(177)
monkeypatch.setenv("LMI_BULK_ROWS", "8")
m, z = torch.randn(1, 65, 17, 8), torch.randn(1, 17, 17, 8)
mask = torch.ones(1, 65, 17)
mask[:, ::2, -2:] = 0
pair = torch.ones(1, 17, 17)
pair[..., -2:] = 0
opm = OuterProductMean(8, 5, 8).eval()
pwa = PairWeightedAveraging(8, 8, 4, 2).eval()
for module in (opm, pwa):
    module.proj_o.weight.normal_(0, 0.1)
actual = z.clone()
bulk.opm(opm, actual, m, mask, 3)
torch.testing.assert_close(actual, z + opm(m, mask, 3), rtol=1e-5, atol=1e-5)
for heads in (False, True):
    actual = m.clone()
    bulk.pwa(pwa, actual, z, pair, heads)
    torch.testing.assert_close(actual, m + pwa(m, z, pair, heads), rtol=1e-5, atol=1e-5)
```

- [ ] Run `PYTHONPATH=src python -m pytest -q tests/model/layers`. Verify a deliberately omitted residual fails in a disposable copy. Require finite values, matching shapes and dtypes, and full-element comparisons on these fixtures. Commit the regressions and record their scope.

## 6. Verify recovery and publish the supported workflow

**Files** — `README.md`, `docs/prediction.md`, `docs/validation.md`. Use the repaired code and reference procedure from tasks 1–5.

- [ ] On one CUDA GPU, choose a small public fixture that fits both revisions. Start with `examples/prot_no_msa.yaml`. Use identical local assets, fresh outputs and the same processed features. Run the parent twice to establish variability. Freeze comparison limits and their justification before collecting fork results.
- [ ] Compare the fork with the parent and compare CPU versus GPU confidence heads. Check coordinates after alignment, pLDDT, PAE, PDE, pTM, iPTM and available chain scores. Record maximum errors, missing outputs, runtime, checkpoint startup cost, sampled device memory and host RSS. An absent metric is neither zero nor a pass.
- [ ] Run an uninterrupted checkpoint-enabled control and two independent restarts. Stop only the disposable test process after a completed intermediate layer save, then separately after the sample save. Resume each from its own directory. Verify the next layer or confidence stage, RNG continuity, final outputs and absence of skipped predictions. Require agreement with the control within the predeclared repeatability bounds.
- [ ] Update the Quick Start to clone `https://github.com/drbrownse-hub/lmi4boltz-6gbVRAM` on `lmi4boltz`. Distinguish automatic tiling from opt-in residency and CPU heads. Document exact defaults, units, checkpoint trust, restart examples, single-GPU and batch-size-one limits, affinity exclusion and legacy compatibility. Keep parent instructions clearly labeled.
- [ ] Separate the one-recycle benchmark from the three-recycle restarted run. Reconcile the two reported MSA depths against evidence or mark the discrepancy unresolved. Link the maintained validation procedure. Label untested hardware, templates, affinity and multiple samples explicitly.
- [ ] Follow the published instructions from a clean checkout. Record sanitized results and exact tested revisions in `docs/validation.md`. Commit documentation and evidence together.

## Decision to resume development

The remediation gate passed on the public 117-token fixture. The
[validation record](../../validation.md) contains the final metrics and
diagnostic history. Checkpoint changes are in `d9cf7a3`, tiled operator tests in `ffe1cb0`
and the BF16 precision fix in `a728e7f`.

| Finding | Required evidence | Status |
| --- | --- | --- |
| Credential exposure | Both checkpoint files and logs passed sentinel checks. Legacy risk is documented. | Passed |
| Weight identity | Changed loaded weights or buffers were rejected. Identical reload was accepted. | Passed |
| Regression coverage | Offline collection, CPU parity tests, confidence comparison and both CUDA restarts passed. | Passed |
| Original path | The pinned parent imported independently and passed the comparison on matching settings. | Passed |
| Documentation | A fresh-source prediction, package installation and installed CLI help passed. Scope and limitations are documented. | Passed |

The offline suite passed 31 tests and skipped three optional Boltz-1
regressions because the local checkpoint was absent. The final CUDA suite
used one GPU and one sample. The 1,845-token benchmark, affinity, real
templates and multiple samples remain outside this validation.
