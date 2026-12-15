"""Inference-only, host-backed triangle multiplicative residual update."""
import os
import torch


def tiled_enabled(z, module):
    threshold = int(os.environ.get("BOLTZ_TRI_MIN_TOKENS", "128"))
    return (threshold > 0 and not module.training
            and not torch.is_grad_enabled() and z.shape[1] >= threshold)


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
    # The upstream fallback stores the gated projections in FP32 before
    # its einsum. Keep that behavior, including the mask multiplication.
    # Store k contiguously once so each contraction can use it without repacking.
    a = torch.empty((batch, n, d, n), dtype=torch.float32, device="cpu")
    b = torch.empty_like(a)
    for i in range(0, n, pr):
        ie = min(n, i + pr)
        q = module.norm_in(x[:, i:ie])
        p = (module.p_in(q) * module.g_in(q).sigmoid()).float()
        p.mul_(m[:, i:ie].unsqueeze(-1))
        a[:, i:ie].copy_(p[..., :d].transpose(-1, -2))
        b[:, i:ie].copy_(p[..., d:].transpose(-1, -2))
        del q, p

    # Keep the wider tile on device to minimize passes over the other operand.
    columns_first = jr > ir
    outer, outer_step, inner_step = (b, jr, ir) if columns_first else (a, ir, jr)
    for start in range(0, n, outer_step):
        fixed = slice(start, start + outer_step)
        cached = outer[:, fixed].to(dev)
        for offset in range(0, n, inner_step):
            streamed = slice(offset, offset + inner_step)
            if columns_first:
                ai, bj = a[:, streamed].to(dev), cached
                target = z[:, streamed, fixed]
            else:
                ai, bj = cached, b[:, streamed].to(dev)
                target = z[:, fixed, streamed]
            t = torch.einsum("bidk,bjdk->bijd", ai, bj)
            del ai, bj
            gate = module.g_out(module.norm_in(target)).sigmoid()
            update = module.p_out(module.norm_out(t)) * gate
            target.add_(update)
            del t, gate, update, target
        del cached
    return z
