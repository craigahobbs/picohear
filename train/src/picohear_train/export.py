# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

# Export a trained model for lib/model.js: batch norm folded into the convolution before it (a scale and a bias per
# channel), the weights float32, in a safetensors file (an 8-byte header size, a JSON header, then the tensors) - its
# metadata the network's shape. With --check, also a parity file: a clip's log-mel frames and phone log-probabilities as
# PyTorch computes them, for lib/model.js's test.
#
#     python -m picohear_train.export <model.pt> <out.safetensors> [--check <clip.wav> <check.json>]

import argparse
import json
import struct

import numpy
import torch

from .data import CLASSES, read_wav
from .features import filterbank, log_mel
from .model import Hearer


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
    out['output.weight'] = model.output.weight[:, :, 0]
    out['output.bias'] = model.output.bias
    return {name: tensor.detach().cpu().numpy().astype(numpy.float32) for name, tensor in out.items()}


# Write a safetensors file
def write_safetensors(path, arrays, metadata):
    header = {'__metadata__': {key: str(value) for key, value in metadata.items()}}
    offset = 0
    for name, array in arrays.items():
        header[name] = {'dtype': 'F32', 'shape': list(array.shape), 'data_offsets': [offset, offset + array.nbytes]}
        offset += array.nbytes
    header_bytes = json.dumps(header, separators=(',', ':')).encode('utf-8')
    header_bytes += b' ' * (-len(header_bytes) % 8)
    with open(path, 'wb') as file:
        file.write(struct.pack('<Q', len(header_bytes)))
        file.write(header_bytes)
        for array in arrays.values():
            file.write(array.tobytes())


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('out')
    parser.add_argument('--check', nargs=2, metavar=('WAV', 'JSON'))
    args = parser.parse_args()
    state = torch.load(args.model, map_location='cpu')
    if state.get('cepstra', 0):
        raise ValueError('cepstral smoothing is not exported')
    model = Hearer(CLASSES, channels=state['channels'])
    model.load_state_dict(state['model'])
    model.eval()
    dilations = [block.depthwise.dilation[0] for block in model.blocks]
    arrays = tensors(model)
    write_safetensors(args.out, arrays, {'channels': state['channels'], 'dilations': json.dumps(dilations), 'epoch': state['epoch']})
    parameters = sum(array.size for array in arrays.values())
    print(f'{args.out}: {parameters:,} parameters (batch norm folded), epoch {state["epoch"]}')

    # The parity file: a clip's frames and log-probabilities
    if args.check:
        audio = torch.from_numpy(read_wav(args.check[0]).astype('float32') / 32768)[None, :]
        lengths = torch.tensor([audio.shape[1]])
        with torch.no_grad():
            frames, counts = log_mel(audio, lengths, filterbank())
            log_probs = model(frames, counts)
        with open(args.check[1], 'w', encoding='utf-8') as file:
            json.dump({'wav': args.check[0], 'frames': frames[0].T.numpy().round(5).tolist(), 'logProbs': log_probs[0].numpy().round(5).tolist()}, file)
        print(f'{args.check[1]}: {frames.shape[2]} frames, {log_probs.shape[1]} outputs')


if __name__ == '__main__':
    main()
