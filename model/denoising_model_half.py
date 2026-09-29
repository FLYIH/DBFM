"""Half-parameter variant of denoising_model_small.ConditionalModel.

Same architecture (HNF + Mamba1D, two streams, bridges); only the channel width is
reduced 80 -> 56 so that the total parameter count is ~50% (4.58M -> 2.30M).
Used to check whether the gain of the trend/periodic two-branch setup comes just
from having 2x the parameters.
"""
from .denoising_model_small import ConditionalModel as _Base

HALF_FEATS = 56


class ConditionalModel(_Base):
    def __init__(self, feats=HALF_FEATS, in_channels=12):
        super().__init__(feats=HALF_FEATS, in_channels=in_channels)
