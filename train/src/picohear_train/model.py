# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

# The network: log-mel frames (BANDS x frames, every 10 ms) to phone scores every 20 ms - a strided convolution, then
# residual blocks of a depthwise convolution over time (each channel's own filter: how a feature moves) and a pointwise
# one (the channels mixed: which features go together), dilated to see about a second, then the phone scores.

import torch
from torch import nn

from .features import BANDS


# A residual block: depthwise convolution (kernel, dilation), pointwise convolution, batch norm, ReLU
class Block(nn.Module):

    def __init__(self, channels, kernel, dilation):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation, groups=channels, bias=False)
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, frames):
        return frames + torch.relu(self.norm(self.pointwise(self.depthwise(frames))))


# The network - classes is the phones and CTC's blank
class Hearer(nn.Module):

    def __init__(self, classes, channels=256, kernel=5, dilations=(1, 2, 4, 1, 2, 4)):
        super().__init__()
        self.input = nn.Conv1d(BANDS, channels, 5, stride=2, padding=2, bias=False)
        self.input_norm = nn.BatchNorm1d(channels)
        self.blocks = nn.Sequential(*[Block(channels, kernel, dilation) for dilation in dilations])
        self.output = nn.Conv1d(channels, classes, 1)

    # Phone log-probabilities (batch x frames x classes) of log-mel frames (batch x BANDS x frames)
    def forward(self, frames):
        hidden = torch.relu(self.input_norm(self.input(frames)))
        return torch.log_softmax(self.output(self.blocks(hidden)), dim=1).transpose(1, 2)


# The output frames of input frames
def output_frames(counts):
    return torch.div(counts + 1, 2, rounding_mode='floor')
