import pytorch_lightning
import torch
import torch.nn as nn

import unittest

from boltz.model.layers.triangular_attention.attention import TriangleAttention


class TriangleAttentionTest(unittest.TestCase):
    @torch.no_grad()
    def setUp(self):
        self.c_in = 128
        self.c_hidden = 32
        self.no_heads = 1

        pytorch_lightning.seed_everything(1100)
        self.layer = TriangleAttention(self.c_in, self.c_hidden, self.no_heads)

        self.layer.eval()

        # Initialize layer
        for name, param in self.layer.named_parameters():
            nn.init.normal_(param, mean=0.0, std=0.1)

    def test_chunk(self):
        chunk_sizes = [16, 33, 64, 100]
        B, N = 1, 99
        m = torch.randn(size=(B, N, N, self.c_in))
        valid = torch.arange(N) < N - 3
        mask = (valid[:, None] & valid[None, :]).float().expand(B, -1, -1)

        assert mask.any() and (mask == 0).any()
        with torch.no_grad():
            exp_output = self.layer(x=m, mask=mask)
            for chunk_size in chunk_sizes:
                with self.subTest(chunk_size=chunk_size):
                    act_output = self.layer(x=m, mask=mask, chunk_size=chunk_size)
                    torch.testing.assert_close(act_output, exp_output, atol=1e-6, rtol=1e-5)
