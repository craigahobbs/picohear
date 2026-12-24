# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The network: log-mel frames (BANDS x frames, every 10 ms) to phone scores every 20 ms - a strided convolution, then
residual blocks of a depthwise convolution over time (each channel's own filter: how a feature moves) and a pointwise
one (the channels mixed: which features go together), dilated to see about two seconds each way, each channel then scaled
by what the utterance's average says (squeeze-and-excitation: whose voice, which room), then the phone scores.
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


# A block's depthwise kernel, and the channels its utterance's average is squeezed to
KERNEL = 9
SQUEEZED = 24


# A residual block: depthwise convolution (dilated), pointwise convolution, batch norm, SiLU, squeeze-and-excitation (each
# channel scaled, 0 to 1, by the utterance's average of the channels), dropout
class Block(nn.Module):

    def __init__(self, channels, dilation, dropout):
        super().__init__()
        padding = dilation * (KERNEL - 1) // 2
        self.depthwise = nn.Conv1d(channels, channels, KERNEL, padding=padding, dilation=dilation, groups=channels, bias=False)
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = MaskedNorm(channels)
        self.squeeze = nn.Conv1d(channels, SQUEEZED, 1)
        self.excite = nn.Conv1d(SQUEEZED, channels, 1)
        self.dropout = nn.Dropout(dropout)

    # The frames past the utterances' ends are masked; averaged is the mask of the frames the average is of
    def forward(self, frames, mask, averaged):
        hidden = nn.functional.silu(self.norm(self.pointwise(self.depthwise(frames)), mask))
        average = (hidden * averaged).sum(dim=2, keepdim=True) / averaged.sum(dim=2, keepdim=True)
        hidden = hidden * torch.sigmoid(self.excite(nn.functional.silu(self.squeeze(average))))
        return (frames + self.dropout(hidden)) * mask


# The network - classes is the phones and CTC's blank
# The blocks' dilations, unless a run chooses others (a checkpoint without them has these)
DILATIONS = (1, 2, 4, 1, 2, 4)


class Hearer(nn.Module):

    def __init__(self, classes, channels=256, dilations=DILATIONS, dropout=0):
        super().__init__()
        self.input = nn.Conv1d(BANDS, channels, 5, stride=2, padding=2, bias=False)
        self.input_norm = MaskedNorm(channels)
        self.blocks = nn.ModuleList([Block(channels, dilation, dropout) for dilation in dilations])
        self.output = nn.Conv1d(channels, classes, 1)

    # Phone log-probabilities (batch x frames x classes) of log-mel frames (batch x BANDS x frames, counts) - each layer's
    # frames past an utterance's end are zero, as a whole utterance's convolutions see at inference. averaged is the mask of
    # the output frames the blocks' averages are of (batch x 1 x frames - the utterance's, unless the training says)
    def forward(self, frames, counts, averaged=None):
        hidden = self.input(frames)
        mask = (torch.arange(hidden.shape[2], device=frames.device)[None, :] < output_frames(counts)[:, None]).float()[:, None, :]
        hidden = torch.relu(self.input_norm(hidden, mask)) * mask
        for block in self.blocks:
            hidden = block(hidden, mask, mask if averaged is None else averaged)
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


# The convolutions whose weights are quantized (export.py's quantized) - all but the depthwise ones: they are 2% of the
# weights, and rounding them costs as much as rounding all the pointwise ones
def convolutions(model):
    blocks = [layer for block in model.blocks for layer in (block.pointwise, block.squeeze, block.excite)]
    return [model.input, *blocks, model.output]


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
