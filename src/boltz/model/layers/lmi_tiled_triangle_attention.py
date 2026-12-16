"""Inference-only tiled triangle attention residual update."""
import os
import torch

from boltz.model.layers.triangular_attention.primitives import (
    _attention,
    softmax_no_cast,
)


def attention_enabled(z, module):
    threshold = int(os.environ.get("BOLTZ_TRI_ATTN_MIN_TOKENS", "128"))
    return (threshold > 0 and not module.training and not torch.is_grad_enabled()
            and z.ndim == 4 and z.shape[1] >= threshold)


def _query_ranges(n, group_tiles):
    override = os.environ.get("BOLTZ_TRI_ATTN_QUERIES")
    if override is not None or not group_tiles:
        width = 256 if override is None else max(1, int(override))
        return [(lo, min(n, lo + width)) for lo in range(0, n, width)]

    # Combining a partial tile with full tiles can change BF16 rounding.
    full = n - n % 256
    ranges = [(lo, min(full, lo + 1024)) for lo in range(0, full, 1024)]
    if full < n:
        ranges.append((full, n))
    return ranges


def _aligned_attention(q, padded_k, v, mask_bias, bias):
    # Crop the extra key scores before softmax. Padding values would change
    # the reduction order of the final matrix multiplication.
    scores = (q @ padded_k.transpose(-1, -2))[..., :v.shape[-2]]
    for mask in mask_bias:
        scores.add_(mask)
    # Adding out of place restores contiguous rows for softmax.
    scores = scores + bias
    scores = softmax_no_cast(scores)
    return scores @ v


def triangle_attention_add_(module, z, mask):
    """Use the original unfused MHA, preserving all keys and global bias."""
    assert z.ndim == 4 and z.shape[1] == z.shape[2]
    assert mask.shape == z.shape[:-1]
    assert not module.training and not torch.is_grad_enabled()
    rows = max(1, int(os.environ.get("BOLTZ_TRI_ATTN_ROWS", "1")))
    bias_rows = max(1, int(os.environ.get("BOLTZ_TRI_ATTN_BIAS_ROWS", "8")))
    # The ending-node implementation uses the same calculation transposed.
    x = z if module.starting else z.transpose(1, 2)
    m = mask if module.starting else mask.transpose(1, 2)
    b, n, _, _ = x.shape
    # Reading a scalar on the host would break graph capture.
    all_valid = (
        hasattr(torch.compiler, "is_compiling")
        and not torch.compiler.is_compiling()
        and not (mask.is_cuda and torch.cuda.is_current_stream_capturing())
        and bool((mask == 1).all())
    )
    mha = module.mha
    # Cache the complete GLOBAL bias before changing any part of x.
    # Only the small head dimension is retained, not the normalised C channels.
    bias = None
    for lo in range(0, n, bias_rows):
        hi = min(n, lo + bias_rows)
        block = module.linear(module.layer_norm(x[:, lo:hi].contiguous()))
        if bias is None:
            bias = torch.empty((b, module.no_heads, n, n),
                               device=block.device, dtype=block.dtype)
        bias[:, :, lo:hi, :].copy_(block.permute(0, 3, 1, 2))
        del block
    bias = bias.unsqueeze(1)  # B, 1, H, Q, K
    # Limit each grouped BF16 score tensor to 16 MiB (4 x 1024 x 2048).
    group_tiles = (
        bias.is_cuda and bias.dtype == torch.bfloat16
        and b == rows == 1 and module.no_heads <= 4 and n <= 2048
        and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    )
    query_ranges = _query_ranges(n, group_tiles)
    # Align wide BF16 score products to eight keys on the default path.
    key_pad = 0
    if (
        group_tiles and n >= 768 and mha.c_hidden == 32
        and module.no_heads == 4 and "BOLTZ_TRI_ATTN_QUERIES" not in os.environ
    ):
        key_pad = -n % 8
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        # Independent anchor rows. Keep this normalised snapshot until
        # every query in these rows has been updated.
        norm = module.layer_norm(x[:, lo:hi].contiguous())
        mask_bias = []
        if not all_valid:
            mask_bias.append(module.inf * (m[:, lo:hi, None, None, :] - 1))
        # All query tiles share these projections of the original anchor rows.
        k, v = mha._prep_kv(norm)
        padded_k = torch.nn.functional.pad(k, (0, 0, 0, key_pad)) if key_pad else None
        for qlo, qhi in query_ranges:
            q_x = norm[:, :, qlo:qhi, :]
            q = mha._prep_q(q_x)
            tile_bias = bias[..., qlo:qhi, :]
            # Small tails can select a different GEMM and change rounding.
            if padded_k is not None and qhi - qlo >= 256:
                attended = _aligned_attention(q, padded_k, v, mask_bias, tile_bias)
            else:
                attended = _attention(q, k, v, mask_bias + [tile_bias])
            del q
            update = mha._wrap_up(attended.transpose(-2, -3), q_x)
            x[:, lo:hi, qlo:qhi, :].add_(update)
            del update, attended, q_x
        del norm, k, v, padded_k, mask_bias
    return z
