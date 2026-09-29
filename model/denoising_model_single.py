"""Single-branch variant of denoising_model_small.ConditionalModel.

The condition stream (stream_cond, fed with the clean LR signal y0) is removed.
Only the x_t stream is kept; the time embedding is injected into it with the same
Bridge (FiLM) modules as before, added back to the same stream as a residual.
forward(x, cond, noise_scale) keeps the original signature so FlowMatching is
unchanged; `cond` is ignored.
"""
import torch.nn as nn
from .denoising_model_small import (Conv1d, PositionalEncoding, HNFBlock,
                                    Mamba1DBlock, Bridge)


class ConditionalModel(nn.Module):
    def __init__(self, feats=80, in_channels=12):
        super().__init__()
        self.stream_x = nn.ModuleList([
            nn.Sequential(Conv1d(in_channels, feats, 9, padding=4, padding_mode='reflect'),
                          nn.LeakyReLU(0.2)),
            HNFBlock(feats, feats, 1),
            Mamba1DBlock(feats),
            HNFBlock(feats, feats, 2),
            Mamba1DBlock(feats),
            Mamba1DBlock(feats),
        ])
        self.embed = PositionalEncoding(feats)
        self.bridge = nn.ModuleList([Bridge(feats, feats) for _ in self.stream_x])
        self.conv_out = Conv1d(feats, in_channels, 9, padding=4, padding_mode='reflect')

    def forward(self, x, cond, noise_scale):
        noise_embed = self.embed(noise_scale)
        for layer, br in zip(self.stream_x, self.bridge):
            x = layer(x)
            x = x + br(x, noise_embed)
        return self.conv_out(x)
