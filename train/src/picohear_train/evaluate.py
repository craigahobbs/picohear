# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
A trained model's phone error rate on each measurement set

    python -m picohear_train.evaluate <model.pt> <speech manifest> <test manifest> [<people manifest>]
"""

import argparse

import torch

from . import training_device
from .data import CLASSES, load_clips
from .features import filterbank, smoothing
from .model import DILATIONS, Hearer
from .train import phone_error_rate


# Main
def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picohear_train.evaluate')
    parser.add_argument('model')
    parser.add_argument('speech')
    parser.add_argument('test')
    parser.add_argument('people', nargs='?')
    args = parser.parse_args(argv)
    device = training_device()
    state = torch.load(args.model, map_location=device)
    model = Hearer(CLASSES, channels=state['channels'], dilations=state.get('dilations', DILATIONS)).to(device)
    model.load_state_dict(state['model'])
    cepstra = state.get('cepstra', 0)
    smooth = smoothing(cepstra).to(device) if cepstra else None
    sets = {
        'val': (args.speech, 'split', 'val'),
        'val-voice': (args.speech, 'split', 'val-voice'),
        'test-general': (args.test, 'set', 'general'),
        'test-commands': (args.test, 'set', 'commands'),
        'test-human': (args.test, 'set', 'human'),
        'people-dev': (args.people, 'split', 'dev')
    }
    bank = filterbank().to(device)
    print(f'{args.model} (epoch {state["epoch"]})')
    for name, (manifest, field, value) in sets.items():
        clips = load_clips(manifest, field, {value}) if manifest else []
        if clips:
            print(f'  {name:14s} PER {phone_error_rate(model, clips, bank, smooth, device):6.1%} ({len(clips)} clips)', flush=True)


if __name__ == '__main__':
    main()
