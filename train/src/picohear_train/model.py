# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The network: log-mel frames (BANDS x frames, every 10 ms) to phone scores every 20 ms - a strided convolution, then
residual blocks of a depthwise convolution over time (each channel's own filter: how a feature moves) and a pointwise
one (the channels mixed: which features go together), dilated to see about a second, then the phone scores.
"""

import torch
from torch import nn
from torch.nn.utils import parametrize

from .features import BANDS


# Batch norm over a batch's real frames - not the padding past each utterance's end
class MaskedNorm(nn.BatchNorm1d):

    # (its mask is an argument BatchNorm1d's forward doesn't have)
    def forward(self, frames, mask):  # pylint: disable=arguments-differ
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
        padding = dilation * (kernel - 1) // 2
        self.depthwise = nn.Conv1d(channels, channels, kernel, padding=padding, dilation=dilation, groups=channels, bias=False)
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = MaskedNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, frames, mask):
        return (frames + self.dropout(torch.relu(self.norm(self.pointwise(self.depthwise(frames)), mask)))) * mask


# The network - classes is the phones and CTC's blank
# The blocks' dilations, unless a run chooses others (a checkpoint without them has these)
DILATIONS = (1, 2, 4, 1, 2, 4)


class Hearer(nn.Module):

    def __init__(self, classes, channels=256, kernel=5, dilations=DILATIONS, dropout=0):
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


# Quantization-aware training: a weight's forward value is its quantized value - each row's (output channel's) groups of
# GROUP weights scaled by their largest (a float16 scale), as export.py stores them - and its gradient passes straight
# through to the float weight
GROUP = 32


class Quantized(nn.Module):

    def __init__(self, bits):
        super().__init__()
        self.top = 2 ** (bits - 1) - 1

    def forward(self, weight):
        rows = weight.reshape(weight.shape[0], -1)
        width = -(-rows.shape[1] // GROUP) * GROUP
        groups = nn.functional.pad(rows, (0, width - rows.shape[1])).reshape(-1, GROUP)
        scales = (groups.detach().abs().amax(dim=1, keepdim=True) / self.top).half().float()
        scales = torch.where(scales == 0, torch.ones_like(scales), scales)
        quantized = torch.clamp(torch.round(groups / scales), -self.top, self.top) * scales
        values = (groups + (quantized - groups).detach()).reshape(rows.shape[0], width)[:, :rows.shape[1]]
        return values.reshape(weight.shape)


# The network's convolutions (their weights - the ones export.py quantizes)
def convolutions(model):
    return [model.input, *[layer for block in model.blocks for layer in (block.depthwise, block.pointwise)], model.output]


# Train a network's weights quantized
def quantize_weights(model, bits):
    for layer in convolutions(model):
        parametrize.register_parametrization(layer, 'weight', Quantized(bits))


# A network's state, its quantized weights as their quantized values (a plain Hearer's state)
def plain_state(model):
    state = model.state_dict()
    for name, layer in model.named_modules():
        if parametrize.is_parametrized(layer, 'weight'):
            del state[f'{name}.parametrizations.weight.original']
            state[f'{name}.weight'] = layer.weight.detach().clone()
    return state
