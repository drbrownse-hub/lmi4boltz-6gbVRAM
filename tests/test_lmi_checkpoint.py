import os
import random
import sys

import numpy as np
import pytest
import torch

from boltz.model.layers import lmi_checkpoint as ck


@pytest.fixture
def restart(tmp_path, monkeypatch):
    for key in os.environ:
        if key.startswith(("LMI_CKPT_", "LMI_BULK_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("LMI_CKPT_DIR", str(tmp_path))
    monkeypatch.setenv("LMI_BULK_RESIDENCY", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "test GPU")
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: None)
    model = torch.nn.Linear(2, 2).eval()
    model.register_buffer("test_buffer", torch.tensor(1))
    model.affinity_prediction = model.skip_run_structure = False
    model.run_trunk_and_structure = model.confidence_prediction = True
    feats = {"token_pad_mask": torch.ones(1, 2)}
    config = {"recycling_steps": 1, "seed": 193, "diffusion": {"step_scale": 1.5}}
    return model, feats, config


def start(restart):
    model, feats, config = restart
    x = feats["token_pad_mask"]
    with torch.no_grad():
        return ck.start(model, feats, config, x, x, x)


def save_layer(session, restart):
    x = restart[1]["token_pad_mask"]
    session.save_layer(0, 1, 3, x, x, restart[1])


def test_checkpoint_omits_secrets(restart, tmp_path, monkeypatch, capsys):
    weights = tmp_path / "weights"
    weights.write_bytes(b"dummy")
    monkeypatch.setenv("LMI_CKPT_WEIGHTS", str(weights))
    monkeypatch.setattr(sys, "argv", ["boltz", "predict", "--api_key_value=FAKE_KEY",
                                      "--msa_server_password", "FAKE_CLI"])
    monkeypatch.setenv("BOLTZ_MSA_PASSWORD", "FAKE_ENV")
    monkeypatch.setenv("BOLTZ_FUTURE_SECRET", "FAKE_FUTURE")
    session = start(restart)
    save_layer(session, restart)
    x = restart[1]["token_pad_mask"]
    session.save_sample(x, x, {"sample_atom_coords": x}, {"key": x}, restart[1])
    for path in (session.trunk_path, session.sample_path):
        assert b"FAKE_" not in path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["boltz", "predict", "--api_key_value", "FAKE_NEW"])
    monkeypatch.setenv("BOLTZ_MSA_PASSWORD", "FAKE_NEW_PASSWORD")
    monkeypatch.setenv("LMI_CKPT_RESUME", "1")
    assert start(restart).resume_sample
    assert "FAKE_" not in capsys.readouterr().out


@pytest.mark.parametrize("change", ["parameter", "buffer", "features", "seed", "step_scale"])
def test_resume_checks_identity(restart, tmp_path, monkeypatch, change):
    weights = tmp_path / "weights"
    weights.write_bytes(b"dummy")
    monkeypatch.setenv("LMI_CKPT_WEIGHTS", str(weights))
    model, feats, config = restart
    session = start(restart)
    save_layer(session, restart)
    original = session.trunk_path.read_bytes()
    monkeypatch.setenv("LMI_CKPT_RESUME", "1")
    monkeypatch.setenv("LMI_CKPT_ALLOW_CODE_CHANGE", "1")
    with torch.no_grad():
        if change == "parameter":
            model.weight[0, 0].add_(1)
        elif change == "buffer":
            model.test_buffer.add_(1)
        elif change == "features":
            feats["token_pad_mask"][0, 0] = 0
        elif change == "seed":
            config["seed"] += 1
        else:
            config["diffusion"]["step_scale"] += 0.1
    with pytest.raises(RuntimeError, match="mismatch"):
        start(restart)
    assert session.trunk_path.read_bytes() == original


def test_trunk_resume_restores_rng_and_layer(restart, monkeypatch):
    x = restart[1]["token_pad_mask"]
    save_layer(start(restart), restart)
    expected = (random.random(), np.random.random(), torch.rand(1))
    # A fresh model with identical state must be allowed to resume.
    model = restart[0]
    clone = torch.nn.Linear(2, 2).eval()
    clone.register_buffer("test_buffer", torch.tensor(0))
    clone.load_state_dict(model.state_dict())
    for name in ("affinity_prediction", "skip_run_structure",
                 "run_trunk_and_structure", "confidence_prediction"):
        setattr(clone, name, getattr(model, name))
    monkeypatch.setenv("LMI_CKPT_RESUME", "1")
    session = start((clone, *restart[1:]))
    assert session.has_layer(0)
    s, z = session.restore_layer(0, restart[1])
    torch.testing.assert_close(s, x)
    torch.testing.assert_close(z, x)
    with session.pairformer(0, restart[1]):
        assert ck.skip_layer(0, 3)
        assert not ck.skip_layer(1, 3)
        with pytest.raises(RuntimeError, match="layer count"):
            ck.skip_layer(1, 4)
    assert (random.random(), np.random.random()) == expected[:2]
    torch.testing.assert_close(torch.rand(1), expected[2])


def test_failed_write_preserves_previous_checkpoint(restart, monkeypatch):
    session = start(restart)
    save_layer(session, restart)
    original = session.trunk_path.read_bytes()

    def fail_write(_obj, stream):
        stream.write(b"incomplete")
        raise OSError("test write failure")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_write)
        with pytest.raises(OSError, match="test write failure"):
            save_layer(session, restart)
    assert session.trunk_path.read_bytes() == original
    assert ck.load(session.trunk_path)["next_layer"] == 1


def test_legacy_format_stays_untouched(restart, tmp_path, monkeypatch):
    path = tmp_path / "trunk.pt"
    torch.save({"format": 1, "identity": {"argv": ["FAKE_LEGACY"]}}, path)
    original = path.read_bytes()
    monkeypatch.setenv("LMI_CKPT_RESUME", "1")
    with pytest.raises(RuntimeError, match="Unsupported restart checkpoint format"):
        start(restart)
    assert path.read_bytes() == original


def test_disabled_checkpoint_skips_model_hash(restart, monkeypatch):
    monkeypatch.delenv("LMI_CKPT_DIR")

    def unexpected_state():
        pytest.fail("disabled checkpoint read the model state")

    monkeypatch.setattr(restart[0], "state_dict", unexpected_state)
    assert start(restart) is None
