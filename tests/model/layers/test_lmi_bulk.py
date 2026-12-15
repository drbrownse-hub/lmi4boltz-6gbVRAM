import pytest
import torch

from boltz.model.layers import lmi_bulk_helpers as bulk
from boltz.model.layers.outer_product_mean import OuterProductMean
from boltz.model.layers.pair_averaging import PairWeightedAveraging


@pytest.fixture
def msa_inputs(monkeypatch):
    torch.manual_seed(177)
    monkeypatch.setenv("LMI_BULK_ROWS", "8")
    monkeypatch.setenv("LMI_BULK_MSA_SEQS", "16")
    monkeypatch.setenv("LMI_BULK_OPM_COLS", "7")
    return torch.randn(1, 65, 17, 8), torch.randn(1, 17, 17, 8)


@pytest.mark.parametrize("chunk", [None, 3])
@torch.no_grad()
def test_streamed_outer_product(msa_inputs, chunk):
    m, z = msa_inputs
    mask = torch.ones(1, 65, 17)
    mask[:, ::2, -2:] = 0
    mask[:, :, -1] = 0
    module = OuterProductMean(8, 5, 8).eval()
    module.proj_o.weight.normal_(0, 0.1)
    actual = z.clone()
    bulk.opm(module, actual, m, mask, chunk)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, z + module(m, mask, chunk), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunk_heads", [False, True])
@torch.no_grad()
def test_streamed_pair_weighted_average(msa_inputs, chunk_heads):
    m, z = msa_inputs
    mask = torch.ones(1, 17, 17)
    mask[..., -2:] = 0
    module = PairWeightedAveraging(8, 8, 4, 2).eval()
    module.proj_o.weight.normal_(0, 0.1)
    actual = m.clone()
    bulk.pwa(module, actual, z, mask, chunk_heads)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual, m + module(m, z, mask, chunk_heads), rtol=1e-5, atol=1e-5
    )
