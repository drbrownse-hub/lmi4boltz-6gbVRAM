"""Inference-only, host-backed triangle multiplicative residual update."""
import os
import torch


def tiled_enabled(z, module):
    threshold = int(os.environ.get("BOLTZ_TRI_MIN_TOKENS", "128"))
    return (threshold > 0 and not module.training
            and not torch.is_grad_enabled() and z.shape[1] >= threshold)


def _can_cache_bf16(projection, mask):
    # A binary mask preserves BF16 values. Avoid a host read during graph capture.
    return (
        projection.is_cuda
        and projection.dtype == torch.bfloat16
        and torch.is_autocast_enabled()
        and hasattr(torch.compiler, "is_compiling")
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
        and bool(((mask == 0) | (mask == 1)).all())
    )


def triangle_add_(module, z, mask, incoming=False):
    # The unmodified non-fused LMI path is the numerical reference.
    # Store its projected, masked operands in host memory. No reduction
    # over the shared triangle index k is truncated or split.
    assert z.ndim == 4 and z.shape[1] == z.shape[2]
    assert mask.shape == z.shape[:-1]
    batch, n, _, d = z.shape
    dev = z.device
    pr = max(1, int(os.environ.get("BOLTZ_TRI_PROJECT_ROWS", "8")))
    ir = max(1, int(os.environ.get("BOLTZ_TRI_ROWS", "32")))
    jr = max(1, int(os.environ.get("BOLTZ_TRI_COLS", "64")))
    x = z.transpose(1, 2) if incoming else z
    m = mask.transpose(1, 2) if incoming else mask
    if n == 0:
        return z
    for i in range(0, n, pr):
        ie = min(n, i + pr)
        q = module.norm_in(x[:, i:ie])
        p = module.p_in(q) * module.g_in(q).sigmoid()
        if i == 0:
            compact = n > 1 and _can_cache_bf16(p, mask)
            dtype = torch.bfloat16 if compact else torch.float32
            # Keep k contiguous so each contraction can use it without repacking.
            a = torch.empty((batch, n, d, n), dtype=dtype, device="cpu")
            b = torch.empty_like(a)
        p = p.float()
        p.mul_(m[:, i:ie].unsqueeze(-1))
        a[:, i:ie].copy_(p[..., :d].transpose(-1, -2))
        b[:, i:ie].copy_(p[..., d:].transpose(-1, -2))
        del q, p

    # Keep the wider tile on device to minimize passes over the other operand.
    columns_first = jr > ir
    if columns_first:
        outer, inner, outer_step, inner_step = b, a, jr, ir
    else:
        outer, inner, outer_step, inner_step = a, b, ir, jr
    # Pair transfers without changing the matrix shapes used for arithmetic.
    cache_step = 2 * outer_step if compact else outer_step
    for start in range(0, n, cache_step):
        cached = outer[:, start:start + cache_step].to(dev).split(outer_step, dim=1)
        for offset in range(0, n, inner_step):
            streamed = slice(offset, offset + inner_step)
            moving = inner[:, streamed].to(dev)
            for index, tile in enumerate(cached):
                position = start + index * outer_step
                fixed = slice(position, position + outer_step)
                if columns_first:
                    ai, bj = moving, tile
                    target = z[:, streamed, fixed]
                else:
                    ai, bj = tile, moving
                    target = z[:, fixed, streamed]
                t = torch.einsum("bidk,bjdk->bijd", ai, bj)
                del ai, bj
                if index + 1 == len(cached):
                    del moving
                gate = module.g_out(module.norm_in(target)).sigmoid()
                update = module.p_out(module.norm_out(t)) * gate
                target.add_(update)
                del t, gate, update, target
        del cached, tile
    return z
