# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.export
"""

import json
import os
import struct
import tempfile
import unittest

import numpy
import torch
from torch import nn

from picohear_train import export
from picohear_train.data import CLASSES
from picohear_train.export import GROUP, folded, pack, quantize, quantized, tensors, write_safetensors
from picohear_train.features import BANDS, filterbank, log_mel
from picohear_train.model import DILATIONS as MODEL_DILATIONS, KERNEL, SQUEEZED

from .helpers import CHANNELS, DILATIONS, clip_samples, run_main, run_module, write_checkpoint, write_wav


# Read a safetensors file - (its arrays, its metadata)
def read_safetensors(path):
    with open(path, 'rb') as file:
        data = file.read()
    size = struct.unpack('<Q', data[:8])[0]
    header = json.loads(data[8:8 + size])
    metadata = header.pop('__metadata__')
    dtypes = {'F32': numpy.float32, 'F16': numpy.float16, 'U8': numpy.uint8}
    arrays = {
        name: numpy.frombuffer(data[8 + size + entry['data_offsets'][0]:8 + size + entry['data_offsets'][1]], dtype=dtypes[entry['dtype']])
        .reshape(entry['shape'])
        for name, entry in header.items()
    }
    return arrays, metadata


# Unpack integers of bits each (pack's inverse)
def unpack(packed, bits, count):
    bit_values = numpy.unpackbits(packed, bitorder='little')[:count * bits].reshape(count, bits)
    return (bit_values.astype(numpy.int64) << numpy.arange(bits)).sum(axis=1)


# The network's phone log-probabilities (frames x classes) of one utterance's log-mel frames (BANDS x frames), from its
# exported tensors - as lib/model.js computes them: batch norm folded
def exported_forward(arrays, dilations, frames):

    # An exported tensor
    def weight(name):
        return torch.from_numpy(arrays[name])

    hidden = torch.relu(nn.functional.conv1d(frames[None, :, :], weight('input.weight'), weight('input.bias'), stride=2, padding=2))
    for ix, dilation in enumerate(dilations):
        depthwise = weight(f'blocks.{ix}.depthwise.weight')
        kernel = depthwise.shape[1]
        convolved = nn.functional.conv1d(hidden, depthwise[:, None, :], padding=dilation * (kernel - 1) // 2, dilation=dilation,
                                         groups=hidden.shape[1])
        pointwise_weight = weight(f'blocks.{ix}.pointwise.weight')[:, :, None]
        pointwise = nn.functional.conv1d(convolved, pointwise_weight, weight(f'blocks.{ix}.pointwise.bias'))
        mixed = nn.functional.silu(pointwise)
        squeeze, excite = [(weight(f'blocks.{ix}.{name}.weight'), weight(f'blocks.{ix}.{name}.bias')) for name in ('squeeze', 'excite')]
        squeezed = nn.functional.silu(nn.functional.linear(mixed.mean(dim=2), *squeeze))
        hidden = hidden + mixed * torch.sigmoid(nn.functional.linear(squeezed, *excite))[:, :, None]
    scores = nn.functional.conv1d(hidden, weight('output.weight')[:, :, None], weight('output.bias'))
    return torch.log_softmax(scores, dim=1)[0].T


class TestExport(unittest.TestCase):

    def test_folded(self):
        torch.manual_seed(9)
        norm = nn.BatchNorm1d(3)
        with torch.no_grad():
            norm.running_mean.copy_(torch.randn(3))
            norm.running_var.copy_(torch.rand(3) + 0.5)
            norm.weight.copy_(torch.randn(3))
            norm.bias.copy_(torch.randn(3))
        norm.eval()
        frames = torch.randn(2, 3, 5)
        scale, bias = folded(norm)
        self.assertTrue(torch.allclose(frames * scale[None, :, None] + bias[None, :, None], norm(frames), atol=1e-5))

    def test_tensors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = write_checkpoint(os.path.join(temp_dir, 'best.pt'))

        # The model's running statistics, so the folding matters
        with torch.no_grad():
            for norm in [model.input_norm, *[block.norm for block in model.blocks]]:
                norm.running_mean.uniform_(-0.5, 0.5)
                norm.running_var.uniform_(0.5, 2)
        arrays = tensors(model)
        self.assertEqual(arrays['input.weight'].shape, (CHANNELS, BANDS, 5))
        self.assertEqual(arrays['blocks.1.depthwise.weight'].shape, (CHANNELS, KERNEL))
        self.assertEqual(arrays['blocks.1.pointwise.weight'].shape, (CHANNELS, CHANNELS))
        self.assertEqual(arrays['blocks.1.squeeze.weight'].shape, (SQUEEZED, CHANNELS))
        self.assertEqual(arrays['blocks.1.excite.weight'].shape, (CHANNELS, SQUEEZED))
        self.assertEqual(arrays['output.weight'].shape, (CLASSES, CHANNELS))
        self.assertTrue(all(array.dtype == numpy.float32 for array in arrays.values()))

        # The exported network computes what the model does
        torch.manual_seed(10)
        frames = torch.randn(BANDS, 12)
        with torch.no_grad():
            expected = model(frames[None, :, :], torch.tensor([12]))[0]
        self.assertTrue(torch.allclose(exported_forward(arrays, DILATIONS, frames), expected, atol=1e-4))

    def test_quantize(self):
        rng = numpy.random.default_rng(11)
        array = rng.standard_normal((3, 2, GROUP - 4)).astype(numpy.float32)
        array[2] = 0
        integers, scales = quantize(array, 4)

        # Each row's groups of GROUP weights (the last short): integers from 0 to 14, a float16 scale per group
        self.assertEqual(integers.shape, (3 * 2 * (GROUP - 4),))
        self.assertEqual(scales.shape, (3 * 2,))
        self.assertEqual(scales.dtype, numpy.float16)
        self.assertTrue(0 <= integers.min() and integers.max() <= 14)
        rows = array.reshape(3, -1)
        steps = (integers - 7).reshape(3, -1)
        groups = [(row, slice(0, GROUP)) for row in range(3)] + [(row, slice(GROUP, None)) for row in range(3)]
        for row, columns in groups:
            scale = float(scales[row * 2 + (columns.start != 0)])
            values = steps[row, columns] * scale

            # Each group's scale fits its weights at least as well as its largest weight's
            plain = float(numpy.float16(numpy.abs(rows[row, columns]).max() / 7)) or 1
            plain_values = numpy.clip(numpy.round(rows[row, columns] / plain), -7, 7) * plain
            self.assertLessEqual(((values - rows[row, columns]) ** 2).sum(), ((plain_values - rows[row, columns]) ** 2).sum() + 1e-9)
        self.assertEqual(float(scales[4]), 1)
        self.assertTrue((steps[2] == 0).all())

    def test_pack(self):
        integers = numpy.array([0, 1, 5, 7, 6, 2, 3])
        packed = pack(integers, 3)
        self.assertEqual(packed.dtype, numpy.uint8)
        self.assertEqual(len(packed), 3)
        self.assertEqual(unpack(packed, 3, 7).tolist(), integers.tolist())

        # The first integer in the low bits
        self.assertEqual(pack(numpy.array([1, 2]), 4).tolist(), [0x21])

    def test_quantized(self):
        arrays = {
            'a.weight': numpy.ones((2, 3), dtype=numpy.float32),
            'a.bias': numpy.zeros(2, dtype=numpy.float32),
            'a.depthwise.weight': numpy.full((2, 3), 0.1, dtype=numpy.float32)
        }
        out = quantized(arrays, 5)
        self.assertEqual(list(out), ['a.weight', 'a.weight.scales', 'a.bias', 'a.depthwise.weight'])
        self.assertEqual(unpack(out['a.weight'], 5, 6).tolist(), [30] * 6)
        self.assertTrue(numpy.allclose(out['a.weight.scales'].astype(numpy.float32) * 15, 1, atol=1e-3))
        self.assertIs(out['a.bias'], arrays['a.bias'])

        # The depthwise weights aren't quantized
        self.assertEqual(out['a.depthwise.weight'].dtype, numpy.float16)
        self.assertTrue(numpy.allclose(out['a.depthwise.weight'], 0.1, atol=1e-4))

    def test_write_safetensors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, 'a.safetensors')
            arrays = {
                'a': numpy.arange(3, dtype=numpy.float32),
                'b': numpy.ones((2, 2), dtype=numpy.float16),
                'c': numpy.array([1, 255], dtype=numpy.uint8)
            }
            write_safetensors(path, arrays, {'channels': 8, 'name': 'x'})
            with open(path, 'rb') as file:
                size = struct.unpack('<Q', file.read(8))[0]
            self.assertEqual(size % 8, 0)
            read, metadata = read_safetensors(path)
            self.assertEqual(metadata, {'channels': '8', 'name': 'x'})
            self.assertEqual(list(read), ['a', 'b', 'c'])
            for name, array in arrays.items():
                self.assertTrue(numpy.array_equal(read[name], array))
                self.assertEqual(read[name].dtype, array.dtype)

    def test_main(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'best.pt')
            model = write_checkpoint(model_path)
            out = os.path.join(temp_dir, 'model.safetensors')

            # Float32
            stdout = run_main(export, [model_path, out])
            self.assertRegex(stdout, rf'^{out}: [\d,]+ parameters \(batch norm folded\), epoch 2, \d+\.\d\d MB\n$')
            arrays, metadata = read_safetensors(out)
            self.assertEqual(metadata, {'channels': str(CHANNELS), 'dilations': '[1, 2]', 'epoch': '2'})
            expected = tensors(model)
            self.assertEqual(list(arrays), list(expected))
            self.assertTrue(all(numpy.array_equal(arrays[name], array) for name, array in expected.items()))

            # Quantized to 4 bits, and the parity file (a clip's frames and log-probabilities)
            wav = os.path.join(temp_dir, 'clip.wav')
            write_wav(wav, clip_samples(0))
            check = os.path.join(temp_dir, 'check.json')
            stdout = run_main(export, [model_path, out, '--bits', '4', '--check', wav, check])
            self.assertIn('(batch norm folded), 4-bit, epoch 2', stdout)
            self.assertIn(f'{check}: 47 frames, 24 outputs', stdout)
            arrays, metadata = read_safetensors(out)
            self.assertEqual(metadata['bits'], '4')
            shapes = json.loads(metadata['shapes'])
            self.assertEqual(shapes['output.weight'], [CLASSES, CHANNELS])
            self.assertNotIn('blocks.0.depthwise.weight', shapes)
            self.assertEqual(arrays['blocks.0.depthwise.weight'].dtype, numpy.float16)
            self.assertEqual(arrays['output.weight'].dtype, numpy.uint8)
            self.assertEqual(arrays['output.weight.scales'].dtype, numpy.float16)
            with open(check, encoding='utf-8') as file:
                parity = json.load(file)
            self.assertEqual(parity['wav'], wav)
            audio = torch.from_numpy(clip_samples(0).astype('float32') / 32768)[None, :]
            frames, _ = log_mel(audio, torch.tensor([audio.shape[1]]), filterbank())
            self.assertTrue(numpy.allclose(parity['frames'], frames[0].T.numpy(), atol=1e-4))
            self.assertEqual(numpy.array(parity['logProbs']).shape, (24, CLASSES))

    def test_main_old_checkpoint(self):
        # A checkpoint without its dilations - the default blocks
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'best.pt')
            write_checkpoint(model_path, record_dilations=False)
            out = os.path.join(temp_dir, 'model.safetensors')
            run_main(export, [model_path, out])
            _, metadata = read_safetensors(out)
            self.assertEqual(json.loads(metadata['dilations']), list(MODEL_DILATIONS))

    def test_main_cepstra(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'best.pt')
            write_checkpoint(model_path, cepstra=10)
            with self.assertRaises(ValueError) as context:
                run_main(export, [model_path, os.path.join(temp_dir, 'model.safetensors')])
            self.assertEqual(str(context.exception), 'cepstral smoothing is not exported')

    def test_main_module(self):
        code, stdout = run_module('picohear_train.export', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('usage: python -m picohear_train.export', stdout)
