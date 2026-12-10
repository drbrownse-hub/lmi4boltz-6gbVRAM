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
    a = torch.empty((batch, n, n, d), dtype=torch.float32, device="cpu")
    b = torch.empty_like(a)
    for i in range(0, n, pr):
        ie = min(n, i + pr)
        q = module.norm_in(x[:, i:ie])
        p = (module.p_in(q) * module.g_in(q).sigmoid()).float()
        p.mul_(m[:, i:ie].unsqueeze(-1))
        a[:, i:ie].copy_(p[..., :d])
        b[:, i:ie].copy_(p[..., d:])
        del q, p

    # Each tile reads all k values, and its output gate reads the original
    # z for that tile. Other tiles are independent once a/b are cached.
    for i in range(0, n, ir):
        ie = min(n, i + ir)
        ai = a[:, i:ie].to(dev)
        for j in range(0, n, jr):
            je = min(n, j + jr)
            bj = b[:, j:je].to(dev)
            t = torch.einsum("bikd,bjkd->bijd", ai, bj)
            del bj
            target = z[:, i:ie, j:je]
            gate = module.g_out(module.norm_in(target)).sigmoid()
            update = module.p_out(module.norm_out(t)) * gate
            target.add_(update)
            del t, gate, update, target
        del ai
    return z
