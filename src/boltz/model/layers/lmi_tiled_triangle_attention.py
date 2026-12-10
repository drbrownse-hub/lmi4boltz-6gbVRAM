"""Inference-only tiled triangle attention residual update."""
import os
import torch


def attention_enabled(z, module):
    threshold = int(os.environ.get("BOLTZ_TRI_ATTN_MIN_TOKENS", "128"))
    return (threshold > 0 and not module.training and not torch.is_grad_enabled()
            and z.ndim == 4 and z.shape[1] >= threshold)


def triangle_attention_add_(module, z, mask):
    """Use the original unfused MHA, preserving all keys and global bias."""
    assert z.ndim == 4 and z.shape[1] == z.shape[2]
    assert mask.shape == z.shape[:-1]
    assert not module.training and not torch.is_grad_enabled()
    rows = max(1, int(os.environ.get("BOLTZ_TRI_ATTN_ROWS", "1")))
    queries = max(1, int(os.environ.get("BOLTZ_TRI_ATTN_QUERIES", "256")))
    bias_rows = max(1, int(os.environ.get("BOLTZ_TRI_ATTN_BIAS_ROWS", "8")))
    # The ending-node implementation uses the same calculation transposed.
    x = z if module.starting else z.transpose(1, 2)
    m = mask if module.starting else mask.transpose(1, 2)
    b, n, _, _ = x.shape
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
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        # Independent anchor rows. Keep this normalised snapshot until
        # every query in these rows has been updated.
        norm = module.layer_norm(x[:, lo:hi].contiguous())
        key_mask = m[:, lo:hi, None, None, :]
        mask_bias = module.inf * (key_mask - 1)
        for qlo in range(0, n, queries):
            qhi = min(n, qlo + queries)
            update = module.mha(
                norm[:, :, qlo:qhi, :], norm,
                bias[..., qlo:qhi, :], mask_bias, key_mask,
                use_kernels=False,
            )
            x[:, lo:hi, qlo:qhi, :].add_(update)
            del update
        del norm, key_mask, mask_bias
    return z
