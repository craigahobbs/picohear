# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.model
"""

import unittest

import torch
from torch import nn

from picohear_train.data import CLASSES
from picohear_train.features import BANDS
from picohear_train.model import (
    DILATIONS, GROUP, KERNEL, Block, Hearer, MaskedNorm, Quantized, convolutions, output_frames, plain_state, quantize_weights
)

from .helpers import CHANNELS


# A batch's frames (2 x channels x 6), the second item 4 frames long, and its mask (2 x 1 x 6)
def masked_frames(channels):
    torch.manual_seed(4)
    frames = torch.randn(2, channels, 6)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.float32)[:, None, :]
    return frames * mask, mask


class TestModel(unittest.TestCase):

    def test_masked_norm(self):
        frames, mask = masked_frames(3)
        norm = MaskedNorm(3)
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([1.0, 2.0, 0.5]))
            norm.bias.copy_(torch.tensor([0.0, 1.0, -1.0]))

        # Training: the statistics of the real frames only - as batch norm of the real frames alone
        out = norm(frames, mask)
        real = torch.cat([frames[0], frames[1, :, :4]], dim=1)[None, :, :]
        reference = nn.BatchNorm1d(3)
        reference.load_state_dict(norm.state_dict() | {'running_mean': torch.zeros(3), 'running_var': torch.ones(3)})
        expected = reference(real)[0]
        self.assertTrue(torch.allclose(torch.cat([out[0], out[1, :, :4]], dim=1), expected, atol=1e-5))
        self.assertTrue(torch.allclose(norm.running_mean, reference.running_mean, atol=1e-6))
        self.assertTrue(torch.allclose(norm.running_var, reference.running_var, atol=1e-6))

        # Evaluation: the running statistics
        norm.eval()
        expected = (frames - norm.running_mean[None, :, None]) / torch.sqrt(norm.running_var[None, :, None] + norm.eps) * \
            norm.weight[None, :, None] + norm.bias[None, :, None]
        self.assertTrue(torch.allclose(norm(frames, mask), expected, atol=1e-5))

    def test_block(self):
        frames, mask = masked_frames(4)
        block = Block(4, 2, 0)
        self.assertEqual(block.depthwise.padding, (KERNEL - 1,))
        out = block(frames, mask, mask).detach()
        self.assertEqual(out.shape, frames.shape)
        self.assertEqual(float(out[1, :, 4:].abs().sum()), 0)

        # Each channel scaled by the average of the frames averaged - here, the first two
        block.eval()
        averaged = mask * (torch.arange(6) < 2)
        with torch.no_grad():
            mixed = nn.functional.silu(block.norm(block.pointwise(block.depthwise(frames)), mask))
            squeezed = nn.functional.silu(block.squeeze(mixed[:, :, :2].mean(dim=2, keepdim=True)))
            expected = (frames + mixed * torch.sigmoid(block.excite(squeezed))) * mask
            self.assertTrue(torch.allclose(block(frames, mask, averaged), expected, atol=1e-6))
            self.assertFalse(torch.allclose(block(frames, mask, mask), expected, atol=1e-6))

    def test_hearer(self):
        model = Hearer(CLASSES, channels=CHANNELS, dilations=(1, 2))
        self.assertEqual(len(model.blocks), 2)
        self.assertEqual(len(Hearer(CLASSES, channels=CHANNELS).blocks), len(DILATIONS))
        torch.manual_seed(5)
        log_probs = model(torch.randn(2, BANDS, 9), torch.tensor([9, 5]))
        self.assertEqual(log_probs.shape, (2, 5, CLASSES))
        self.assertTrue(torch.allclose(log_probs.exp().sum(dim=2), torch.ones(2, 5), atol=1e-5))

        # An item's frames past its end don't change its outputs (the second item's 3 outputs)
        model.eval()
        frames = torch.randn(2, BANDS, 9)
        frames[1, :, 5:] = 0
        log_probs = model(frames, torch.tensor([9, 5]))
        alone = model(frames[1:, :, :5], torch.tensor([5]))
        self.assertTrue(torch.allclose(log_probs[1, :3], alone[0], atol=1e-5))

        # The blocks' averages of the first item's first two outputs, and of all the second's
        averaged = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=torch.float32)[:, None, :]
        short = model(frames, torch.tensor([9, 5]), averaged)
        self.assertFalse(torch.allclose(short[0], log_probs[0], atol=1e-5))
        self.assertTrue(torch.allclose(short[1, :3], log_probs[1, :3], atol=1e-5))

    def test_output_frames(self):
        self.assertEqual(output_frames(torch.tensor([1, 2, 3, 4, 9])).tolist(), [1, 1, 2, 2, 5])

    def test_quantized(self):
        quantize = Quantized(4)
        self.assertEqual(quantize.top, 7)

        # Each row's groups of GROUP weights (the last short) on their scale's grid, from -7 to 7 steps
        torch.manual_seed(6)
        weight = torch.randn(3, GROUP + 8, requires_grad=True)
        with torch.no_grad():
            weight[2] = 0
        values = quantize(weight)
        self.assertEqual(values.shape, weight.shape)
        for row in range(2):
            for group in (values[row, :GROUP], values[row, GROUP:]):
                original = (weight[row, :GROUP] if group.shape[0] == GROUP else weight[row, GROUP:]).detach()
                scale = float((original.abs().max() / 7).half())
                steps = group.detach() / scale
                self.assertTrue(torch.allclose(steps, steps.round(), atol=1e-3))
                self.assertLessEqual(float(steps.abs().max()), 7 + 1e-3)
        self.assertEqual(float(values[2].detach().abs().sum()), 0)

        # The gradient passes straight through
        values.sum().backward()
        self.assertTrue(torch.equal(weight.grad, torch.ones_like(weight)))

    def test_quantize_weights(self):
        torch.manual_seed(7)
        model = Hearer(CLASSES, channels=CHANNELS, dilations=(1, 2))
        self.assertEqual(len(convolutions(model)), 2 + 2 * 3)
        plain_keys = set(model.state_dict())
        quantize_weights(model, 4)
        model.eval()

        # Its plain state - the quantized weights' values - is a plain network's, which computes the same
        state = plain_state(model)
        self.assertEqual(set(state), plain_keys)
        plain = Hearer(CLASSES, channels=CHANNELS, dilations=(1, 2))
        plain.load_state_dict(state)
        plain.eval()
        frames = torch.randn(1, BANDS, 8)
        counts = torch.tensor([8])
        self.assertTrue(torch.allclose(plain(frames, counts), model(frames, counts), atol=1e-5))
        self.assertTrue(torch.equal(state['output.bias'], model.output.bias))
