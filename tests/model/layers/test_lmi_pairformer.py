import pytest
import torch

from boltz.model.layers import lmi_tiled_triangle, pairformer
from boltz.model.layers.lmi_tiled_triangle import triangle_add_
from boltz.model.layers.lmi_tiled_triangle_attention import (
    _query_ranges,
    triangle_attention_add_,
)


def make_layer():
    torch.manual_seed(177)
    layer = pairformer.PairformerLayer(
        32, 16, num_heads=4, pairwise_head_width=8, pairwise_num_heads=2, v2=True,
    ).eval()
    for weight in layer.parameters():
        if weight.ndim > 1:
            weight.normal_(0, 0.12)
    return layer


def make_inputs(n):
    s, z = torch.randn(1, n, 32), torch.randn(1, n, n, 16)
    mask = torch.ones(1, n)
    mask[:, -3:] = 0
    return s, z, mask, mask[:, :, None] * mask[:, None, :]


def test_cuda_bf16_chunked_pair_transition(monkeypatch):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires CUDA BF16")

    monkeypatch.setenv("BOLTZ_TRANSITION_ROWS", "8")
    monkeypatch.setenv("BOLTZ_TRANSITION_MIN_TOKENS", "1")
    torch.manual_seed(193)
    transition = pairformer.Transition(128, 512).cuda().eval()
    with torch.no_grad():
        transition.fc3.weight.normal_(0, 0.07)
    # Nine rows from a 1,025-token input exercise a full block and a tail.
    z = torch.randn(1, 9, 1025, 128, device="cuda", dtype=torch.bfloat16)

    # Grad-enabled evaluation casts each projection separately. Compare the
    # same row and channel slices in the optimized inference path.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = z.clone()
        for block in expected.split(8, dim=1):
            block.add_(transition(block, 16).detach())
        with torch.no_grad():
            actual = pairformer._lmi_transition_add_rows(z.clone(), transition, 16)

    assert torch.isfinite(actual).all()
    assert not torch.equal(z, expected)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("n", [37, 127, 128, 129])
@torch.no_grad()
def test_pairformer_tiling(monkeypatch, n):
    layer = make_layer()
    s, z, mask, pair = make_inputs(n)
    keys = ("BOLTZ_TRI_MIN_TOKENS", "BOLTZ_TRI_ATTN_MIN_TOKENS",
            "BOLTZ_TRANSITION_MIN_TOKENS")
    for key in keys:
        monkeypatch.setenv(key, "0")
    monkeypatch.setenv("LMI_BULK_ROWS", "0")

    def forward():
        return layer(s.clone(), z.clone(), mask, pair, chunk_size_tri_attn=8)

    expected = forward()
    for key in keys:
        monkeypatch.delenv(key)
        if n == 37:
            monkeypatch.setenv(key, "37")
    monkeypatch.setenv("LMI_BULK_ROWS", "8")
    monkeypatch.setenv("BOLTZ_TRI_ROWS", "32")
    monkeypatch.setenv("BOLTZ_TRI_COLS", "16")
    monkeypatch.setenv("BOLTZ_TRI_ATTN_QUERIES", "13")

    calls = []

    def multiply(*args, **kwargs):
        calls.append("multiply")
        return triangle_add_(*args, **kwargs)

    def attend(*args, **kwargs):
        calls.append("attend")
        return triangle_attention_add_(*args, **kwargs)

    monkeypatch.setattr(pairformer, "_lmi_triangle_add", multiply)
    monkeypatch.setattr(pairformer, "_lmi_attn_add", attend)
    for result, reference in zip(forward(), expected):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-5)
    assert calls == ([] if n == 127 else ["multiply", "multiply", "attend", "attend"])


@pytest.mark.parametrize("op", ["tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end"])
@pytest.mark.parametrize("amp", [False, True])
@torch.no_grad()
def test_triangle_residual(monkeypatch, op, amp):
    layer = make_layer()
    _, z, _, mask = make_inputs(37)
    module = getattr(layer, op)
    monkeypatch.setenv("BOLTZ_TRI_ROWS", "8")
    monkeypatch.setenv("BOLTZ_TRI_COLS", "16")
    monkeypatch.setenv("BOLTZ_TRI_ATTN_QUERIES", "13")
    actual = z.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        expected = z + module(z.clone(), mask=mask)
        if "mul" in op:
            triangle_add_(module, actual, mask, incoming=op.endswith("_in"))
        else:
            triangle_attention_add_(module, actual, mask)
    assert torch.isfinite(actual).all()
    assert not torch.equal(z, expected)
    # BF16 output rounding can differ between GEMM shapes.
    tolerance = torch.finfo(torch.bfloat16).eps if amp else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("incoming", [False, True])
@pytest.mark.parametrize("rows,cols", [(8, 16), (16, 8), (8, 8)])
@torch.no_grad()
def test_paired_triangle_cache(monkeypatch, incoming, rows, cols):
    layer = make_layer()
    module = layer.tri_mul_in if incoming else layer.tri_mul_out
    _, z, _, mask = make_inputs(37)
    monkeypatch.setenv("BOLTZ_TRI_ROWS", str(rows))
    monkeypatch.setenv("BOLTZ_TRI_COLS", str(cols))
    # Exercise the CUDA cache layout on CPU, including the final unpaired tile.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = triangle_add_(module, z.clone(), mask, incoming)
        monkeypatch.setattr(lmi_tiled_triangle, "_can_cache_bf16", lambda p, m: True)
        actual = triangle_add_(module, z.clone(), mask, incoming)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("n,widths", [
    (255, [255]),
    (512, [512]),
    (1025, [1024, 1]),
    (1845, [1024, 768, 53]),
    (2048, [1024, 1024]),
])
def test_grouped_query_tiles(monkeypatch, n, widths):
    monkeypatch.delenv("BOLTZ_TRI_ATTN_QUERIES", raising=False)
    ranges = _query_ranges(n, group_tiles=True)
    assert [hi - lo for lo, hi in ranges] == widths
    assert [i for lo, hi in ranges for i in range(lo, hi)] == list(range(n))


def test_query_tile_override(monkeypatch):
    monkeypatch.delenv("BOLTZ_TRI_ATTN_QUERIES", raising=False)
    expected = [(0, 256), (256, 512), (512, 513)]
    assert _query_ranges(513, group_tiles=False) == expected
    monkeypatch.setenv("BOLTZ_TRI_ATTN_QUERIES", "256")
    assert _query_ranges(513, group_tiles=True) == expected
    monkeypatch.setenv("BOLTZ_TRI_ATTN_QUERIES", "300")
    assert _query_ranges(513, group_tiles=True) == [(0, 300), (300, 513)]


@pytest.mark.parametrize("op", ["tri_att_start", "tri_att_end"])
@torch.no_grad()
def test_triangle_attention_reuses_key_value_projections(monkeypatch, op):
    module = getattr(make_layer(), op)
    _, z, _, mask = make_inputs(11)
    mask.fill_(1)
    expected = z + module(z, mask=mask)
    monkeypatch.setenv("BOLTZ_TRI_ATTN_ROWS", "4")
    monkeypatch.setenv("BOLTZ_TRI_ATTN_QUERIES", "3")
    key_rows, value_rows = [], []
    module.mha.linear_k.register_forward_hook(lambda _, args, out: key_rows.append(out.shape[1]))
    module.mha.linear_v.register_forward_hook(lambda _, args, out: value_rows.append(out.shape[1]))

    triangle_attention_add_(module, z, mask)

    assert key_rows == value_rows == [4, 4, 3]
    torch.testing.assert_close(z, expected, rtol=1e-5, atol=1e-5)
