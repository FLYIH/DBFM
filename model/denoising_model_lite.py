"""Lite variant of denoising_model_small.ConditionalModel.

Same architecture and block order; the only change is the kernel size of the conv
that merges the bidirectional Mamba output inside each Mamba1DBlock (15 -> MERGE_K).
That conv holds ~2/3 of every Mamba1DBlock's parameters, so shrinking it frees budget
to keep the channel width (feats) larger than a uniform shrink would allow.
"""
import torch.nn as nn
from .denoising_model_small import (ConditionalModel as _Base, Mamba1DBlock,
                                    HNFBlock, Bridge, PositionalEncoding, Conv1d)

MERGE_K = 5


class ConditionalModel(_Base):
    def __init__(self, feats=80, in_channels=12):
        super().__init__(feats=feats, in_channels=in_channels)
        mamba = lambda: Mamba1DBlock(feats, kernel_size=MERGE_K, padding=MERGE_K // 2)
        for stream in (self.stream_x, self.stream_cond):
            for i, layer in enumerate(stream):
                if isinstance(layer, Mamba1DBlock):
                    stream[i] = mamba()
