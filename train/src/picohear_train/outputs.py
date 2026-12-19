# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
A trained model's phone log-probabilities for a measurement set - for the decoder's measurements (tools/wer.js)

    python -m picohear_train.outputs <model.pt> <manifest> <field> <value> <out prefix>

Writes <out prefix>.bin (float32 - each clip's frames x classes, one after another) and <out prefix>.json (each clip's
{"path", "voice", "text", "frames"}, in order)
"""

import argparse
import json

import numpy
import torch

from . import training_device
from .data import CLASSES, batches, load_clips
from .features import filterbank, log_mel, smoothing
from .model import DILATIONS, Hearer, output_frames
from .train import batch_audio


# Main
def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picohear_train.outputs')
    parser.add_argument('model')
    parser.add_argument('manifest')
    parser.add_argument('field')
    parser.add_argument('value')
    parser.add_argument('out')
    args = parser.parse_args(argv)
    device = training_device()
    state = torch.load(args.model, map_location=device)
    model = Hearer(CLASSES, channels=state['channels'], dilations=state.get('dilations', DILATIONS)).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    cepstra = state.get('cepstra', 0)
    smooth = smoothing(cepstra).to(device) if cepstra else None
    bank = filterbank().to(device)
    clips = load_clips(args.manifest, args.field, {args.value})
    outputs = [None] * len(clips)
    with torch.no_grad():
        for indexes in batches(clips, 400, 64, 0):
            audio, lengths = batch_audio(clips, indexes, device)
            frames, counts = log_mel(audio, lengths, bank, smooth)
            log_probs = model(frames, counts).cpu()
            for row, ix in enumerate(indexes):
                outputs[ix] = log_probs[row, :int(output_frames(counts[row]))].numpy().astype(numpy.float32)
    with open(f'{args.out}.bin', 'wb') as file:
        for output in outputs:
            file.write(output.tobytes())
    index = [
        {'path': clip['path'], 'voice': clip['voice'], 'text': clip['text'], 'frames': len(output)}
        for clip, output in zip(clips, outputs)
    ]
    with open(f'{args.out}.json', 'w', encoding='utf-8') as file:
        json.dump(index, file)
    print(f'{args.out}: {len(clips)} clips, {sum(len(output) for output in outputs)} frames')


if __name__ == '__main__':
    main()
