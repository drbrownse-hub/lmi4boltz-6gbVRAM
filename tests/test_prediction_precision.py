from pathlib import Path

import click
import pytest
import torch
from click.testing import CliRunner

from boltz import main


@pytest.mark.parametrize(
    ("model", "accelerator", "reduced_precision"),
    [("boltz2", "gpu", False), ("boltz2", "cpu", True), ("boltz1", "gpu", True)],
)
def test_prediction_bf16_accumulation(tmp_path, monkeypatch, model, accelerator, reduced_precision):
    fixture = Path(__file__).parents[1] / "examples" / "prot_no_msa.yaml"
    observed = []

    def stop_after_setup(_cache):
        observed.append(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        raise click.Abort()

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True)
    monkeypatch.setattr(torch, "set_grad_enabled", lambda _: None)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda _: None)
    monkeypatch.setattr(main, f"download_{model}", stop_after_setup)
    result = CliRunner().invoke(main.cli, [
        "predict", str(fixture), "--cache", str(tmp_path / "cache"),
        "--out_dir", str(tmp_path / "outputs"), "--model", model, "--accelerator", accelerator,
    ])
    assert result.output.endswith("Aborted!\n"), result.exception
    assert observed == [reduced_precision]
