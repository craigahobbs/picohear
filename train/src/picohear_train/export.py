# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
Export a trained model for lib/model.js: batch norm folded into the convolution before it (a scale and a bias per
channel), in a safetensors file (an 8-byte header size, a JSON header, then the tensors) - its metadata the network's
shape. With --check, also a parity file: a clip's log-mel frames and phone log-probabilities as PyTorch computes them
(unquantized), for lib/model.js's test.

The weights are float32, or with --bits, quantized: each output channel's weights (a row - the first dimension), in
groups of 32 (the last may be short), are a float16 scale per group and a signed integer per weight (from
-(2^(bits-1) - 1) to 2^(bits-1) - 1) - the weight is their product. A quantized weight is two
tensors, <name> (U8 - the integers plus 2^(bits-1) - 1, packed: integer i is bits i * bits to (i + 1) * bits, least
significant first) and <name>.scales (F16); the metadata has the bits and the quantized weights' shapes (JSON). The depthwise
weights are float16 (few, and the network hears worse with them rounded), and the biases stay float32. Each group's
scale is the one, of its largest weight over 2^(bits-1) - 1 times 0.5 to 1, that best fits it (least squared error).

    python -m picohear_train.export <model.pt> <out.safetensors> [--bits <3-8>] [--check <clip.wav> <check.json>]
"""

import argparse
import json
import os
import struct

import numpy
import torch

from .data import CLASSES, read_wav
from .features import filterbank, log_mel
from .model import DILATIONS, Hearer


# A batch norm's folded scale and bias (per channel)
def folded(norm):
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    return scale, norm.bias - norm.running_mean * scale


# The exported tensors: name -> float32 array
def tensors(model):
    out = {}
    scale, bias = folded(model.input_norm)
    out['input.weight'] = model.input.weight * scale[:, None, None]
    out['input.bias'] = bias
    for ix, block in enumerate(model.blocks):
        scale, bias = folded(block.norm)
        out[f'blocks.{ix}.depthwise.weight'] = block.depthwise.weight[:, 0, :]
        out[f'blocks.{ix}.pointwise.weight'] = block.pointwise.weight[:, :, 0] * scale[:, None]
        out[f'blocks.{ix}.pointwise.bias'] = bias
        for name, layer in (('squeeze', block.squeeze), ('excite', block.excite)):
            out[f'blocks.{ix}.{name}.weight'] = layer.weight[:, :, 0]
            out[f'blocks.{ix}.{name}.bias'] = layer.bias
    out['output.weight'] = model.output.weight[:, :, 0]
    out['output.bias'] = model.output.bias
    return {name: tensor.detach().cpu().numpy().astype(numpy.float32) for name, tensor in out.items()}


# A weight's quantized integers (from 0 to 2^bits - 2) and float16 scales - each row's groups of GROUP weights (the last
# may be short; model.py's Quantized is the same)
GROUP = 32


def quantize(array, bits):
    top = 2 ** (bits - 1) - 1
    rows = array.reshape(array.shape[0], -1)
    width = -(-rows.shape[1] // GROUP) * GROUP
    groups = numpy.zeros((rows.shape[0], width))
    groups[:, :rows.shape[1]] = rows
    groups = groups.reshape(-1, GROUP)
    largest = numpy.abs(groups).max(axis=1, keepdims=True) / top
    best_error = numpy.full((len(groups), 1), numpy.inf)
    best_scales = numpy.ones((len(groups), 1), dtype=numpy.float16)
    for share in numpy.linspace(0.5, 1, 26):
        scales = (largest * share).astype(numpy.float16)
        scales[scales == 0] = 1
        integers = numpy.clip(numpy.round(groups / scales.astype(numpy.float64)), -top, top)
        error = ((integers * scales.astype(numpy.float64) - groups) ** 2).sum(axis=1, keepdims=True)
        better = error < best_error
        best_error = numpy.where(better, error, best_error)
        best_scales = numpy.where(better, scales, best_scales)
    integers = numpy.clip(numpy.round(groups / best_scales.astype(numpy.float64)), -top, top)
    return (integers + top).astype(numpy.int64).reshape(rows.shape[0], width)[:, :rows.shape[1]].reshape(-1), best_scales.reshape(-1)


# Integers of bits each, packed into bytes (least significant bit first)
def pack(integers, bits):
    return numpy.packbits(((integers[:, None] >> numpy.arange(bits)) & 1).astype(numpy.uint8).reshape(-1), bitorder='little')


# The tensors with their weights quantized - the depthwise ones float16
def quantized(arrays, bits):
    out = {}
    for name, array in arrays.items():
        if name.endswith('.depthwise.weight'):
            out[name] = array.astype(numpy.float16)
        elif name.endswith('.weight'):
            integers, scales = quantize(array, bits)
            out[name] = pack(integers, bits)
            out[f'{name}.scales'] = scales
        else:
            out[name] = array
    return out


# Write a safetensors file (float32, float16, and uint8 tensors)
DTYPES = {numpy.dtype(numpy.float32): 'F32', numpy.dtype(numpy.float16): 'F16', numpy.dtype(numpy.uint8): 'U8'}


def write_safetensors(path, arrays, metadata):
    header = {'__metadata__': {key: str(value) for key, value in metadata.items()}}
    offset = 0
    for name, array in arrays.items():
        header[name] = {'dtype': DTYPES[array.dtype], 'shape': list(array.shape), 'data_offsets': [offset, offset + array.nbytes]}
        offset += array.nbytes
    header_bytes = json.dumps(header, separators=(',', ':')).encode('utf-8')
    header_bytes += b' ' * (-len(header_bytes) % 8)
    with open(path, 'wb') as file:
        file.write(struct.pack('<Q', len(header_bytes)))
        file.write(header_bytes)
        for array in arrays.values():
            file.write(array.tobytes())


# Main
def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picohear_train.export')
    parser.add_argument('model')
    parser.add_argument('out')
    parser.add_argument('--bits', type=int, choices=range(3, 9), help='quantize the weights to this many bits')
    parser.add_argument('--check', nargs=2, metavar=('WAV', 'JSON'))
    args = parser.parse_args(argv)
    state = torch.load(args.model, map_location='cpu')
    if state.get('cepstra', 0):
        raise ValueError('cepstral smoothing is not exported')
    model = Hearer(CLASSES, channels=state['channels'], dilations=state.get('dilations', DILATIONS))
    model.load_state_dict(state['model'])
    model.eval()
    dilations = [block.depthwise.dilation[0] for block in model.blocks]
    arrays = tensors(model)
    metadata = {'channels': state['channels'], 'dilations': json.dumps(dilations), 'epoch': state['epoch']}
    if args.bits:
        out = quantized(arrays, args.bits)
        metadata['bits'] = args.bits
        metadata['shapes'] = json.dumps({name: list(array.shape) for name, array in arrays.items() if f'{name}.scales' in out})
        write_safetensors(args.out, out, metadata)
    else:
        write_safetensors(args.out, arrays, metadata)
    parameters = sum(array.size for array in arrays.values())
    print(f'{args.out}: {parameters:,} parameters (batch norm folded){f", {args.bits}-bit" if args.bits else ""}, epoch {state["epoch"]}, '
          f'{os.path.getsize(args.out) / 1e6:.2f} MB')

    # The parity file: a clip's frames and log-probabilities
    if args.check:
        audio = torch.from_numpy(read_wav(args.check[0]).astype('float32') / 32768)[None, :]
        lengths = torch.tensor([audio.shape[1]])
        with torch.no_grad():
            frames, counts = log_mel(audio, lengths, filterbank())
            log_probs = model(frames, counts)
        with open(args.check[1], 'w', encoding='utf-8') as file:
            json.dump({
                'wav': args.check[0], 'frames': frames[0].T.numpy().round(5).tolist(), 'logProbs': log_probs[0].numpy().round(5).tolist()
            }, file)
        print(f'{args.check[1]}: {frames.shape[2]} frames, {log_probs.shape[1]} outputs')


if __name__ == '__main__':
    main()
