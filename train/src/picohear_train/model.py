# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

# The network: log-mel frames (BANDS x frames, every 10 ms) to phone scores every 20 ms - a strided convolution, then
# residual blocks of a depthwise convolution over time (each channel's own filter: how a feature moves) and a pointwise
# one (the channels mixed: which features go together), dilated to see about a second, then the phone scores.

import torch
from torch import nn

from .features import BANDS


# Batch norm over a batch's real frames - not the padding past each utterance's end
class MaskedNorm(nn.BatchNorm1d):

    def forward(self, frames, mask):
        if not self.training:
            return super().forward(frames)
        count = mask.sum()
        mean = (frames * mask).sum(dim=(0, 2)) / count
        variance = (((frames - mean[None, :, None]) * mask) ** 2).sum(dim=(0, 2)) / count
        with torch.no_grad():
            self.running_mean.lerp_(mean, self.momentum)
            self.running_var.lerp_(variance * count / (count - 1), self.momentum)
        scale = self.weight / torch.sqrt(variance + self.eps)
        return (frames - mean[None, :, None]) * scale[None, :, None] + self.bias[None, :, None]


# A residual block: depthwise convolution (kernel, dilation), pointwise convolution, batch norm, ReLU, dropout
class Block(nn.Module):

    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation, groups=channels, bias=False)
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = MaskedNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, frames, mask):
        return (frames + self.dropout(torch.relu(self.norm(self.pointwise(self.depthwise(frames)), mask)))) * mask


# The network - classes is the phones and CTC's blank
class Hearer(nn.Module):

    def __init__(self, classes, channels=256, kernel=5, dilations=(1, 2, 4, 1, 2, 4), dropout=0):
        super().__init__()
        self.input = nn.Conv1d(BANDS, channels, 5, stride=2, padding=2, bias=False)
        self.input_norm = MaskedNorm(channels)
        self.blocks = nn.ModuleList([Block(channels, kernel, dilation, dropout) for dilation in dilations])
        self.output = nn.Conv1d(channels, classes, 1)

    # Phone log-probabilities (batch x frames x classes) of log-mel frames (batch x BANDS x frames, counts) - each layer's
    # frames past an utterance's end are zero, as a whole utterance's convolutions see at inference
    def forward(self, frames, counts):
        hidden = self.input(frames)
        mask = (torch.arange(hidden.shape[2], device=frames.device)[None, :] < output_frames(counts)[:, None]).float()[:, None, :]
        hidden = torch.relu(self.input_norm(hidden, mask)) * mask
        for block in self.blocks:
            hidden = block(hidden, mask)
        return torch.log_softmax(self.output(hidden), dim=1).transpose(1, 2)


# The output frames of input frames
def output_frames(counts):
    return torch.div(counts + 1, 2, rounding_mode='floor')
