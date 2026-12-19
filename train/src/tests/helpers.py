# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests' shared helpers - tiny clips and their manifests, a tiny network's checkpoint, and a module run as a script
"""

import contextlib
import io
import json
import os
import runpy
import struct
import sys
import unittest.mock
import warnings

import numpy
import torch

from picohear_train.data import CLASSES
from picohear_train.model import DILATIONS as MODEL_DILATIONS, Hearer


# A tiny network's shape - few channels, two blocks
CHANNELS = 8
DILATIONS = (1, 2)


# Write a 16-bit mono 16 kHz WAV file - extra chunks (name, bytes) before its data chunk
def write_wav(path, samples, extra=()):
    data = numpy.asarray(samples, dtype=numpy.int16).tobytes()
    chunks = b''.join(name + struct.pack('<I', len(body)) + body + b'\0' * (len(body) & 1) for name, body in extra)
    fmt = struct.pack('<HHIIHH', 1, 1, 16000, 32000, 2, 16)
    body = b'WAVE' + b'fmt ' + struct.pack('<I', len(fmt)) + fmt + chunks + b'data' + struct.pack('<I', len(data)) + data
    with open(path, 'wb') as file:
        file.write(b'RIFF' + struct.pack('<I', len(body)) + body)


# A clip's samples - a half second (or seconds) of tones and noise, different for each seed
def clip_samples(seed, seconds=0.5):
    rng = numpy.random.default_rng(seed)
    times = numpy.arange(int(16000 * seconds)) / 16000
    tones = sum(numpy.sin(2 * numpy.pi * hz * times) for hz in rng.uniform(100, 3000, 3))
    return (3000 * tones + 300 * rng.standard_normal(len(times))).astype(numpy.int16)


# Write a manifest and its clips - each clip a dict of manifest fields (its path, and field: value), its audio written
def write_manifest(directory, clips):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'clips.jsonl'), 'w', encoding='utf-8') as file:
        for seed, clip in enumerate(clips):
            path = os.path.join(directory, clip['path'])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_wav(path, clip_samples(seed, clip.get('seconds', 0.5)))
            file.write(json.dumps({'text': 'hello there', 'phones': 'HH AH | L OW', **clip}) + '\n')
    return os.path.join(directory, 'clips.jsonl')


# The three manifests a training reads, in a directory - the generated speech (its splits), the test sets, and people's
# speech (its splits) - returns their paths (speech, test, people)
def write_manifests(directory):
    speech = write_manifest(os.path.join(directory, 'speech'), [
        {'path': 'a/1.wav', 'split': 'train', 'voice': 'a'},
        {'path': 'a/2.wav', 'split': 'train', 'voice': 'a', 'phones': 'B AY'},
        {'path': 'b/3.wav', 'split': 'train', 'voice': 'b', 'seconds': 0.7},
        {'path': 'a/4.wav', 'split': 'val', 'voice': 'a'},
        {'path': 'c/5.wav', 'split': 'val-voice', 'voice': 'c'}
    ])
    test = write_manifest(os.path.join(directory, 'test'), [
        {'path': 'general/1.wav', 'set': 'general', 'voice': 'd'},
        {'path': 'commands/2.wav', 'set': 'commands', 'voice': 'd'},
        {'path': 'human/3.wav', 'set': 'human', 'voice': 'e'}
    ])
    people = write_manifest(os.path.join(directory, 'people'), [
        {'path': 'train/1.wav', 'split': 'train', 'voice': 'f'},
        {'path': 'dev/2.wav', 'split': 'dev', 'voice': 'g'}
    ])
    return speech, test, people


# A tiny network (seeded), and its checkpoint (train.py's best.pt) written to path - with record_dilations false, an
# older checkpoint's: the default dilations, not recorded
def write_checkpoint(path, cepstra=0, record_dilations=True):
    torch.manual_seed(3)
    model = Hearer(CLASSES, channels=CHANNELS, dilations=DILATIONS if record_dilations else MODEL_DILATIONS)
    state = {'model': model.state_dict(), 'channels': CHANNELS, 'cepstra': cepstra, 'epoch': 2}
    if record_dilations:
        state['dilations'] = DILATIONS
    torch.save(state, path)
    model.eval()
    return model


# Run a module's main with arguments, on the CPU (the training's device - export, always on the CPU, has none), its
# stdout captured - returns stdout
def run_main(module, args):
    stdout = io.StringIO()
    cpu = torch.device('cpu')
    with contextlib.redirect_stdout(stdout), unittest.mock.patch.object(module, 'training_device', return_value=cpu, create=True):
        module.main(args)
    return stdout.getvalue()


# Run a module as a script (python -m) with arguments - (exit code, stdout)
def run_module(name, args):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout), unittest.mock.patch.object(sys, 'argv', [name] + args), warnings.catch_warnings():
        # runpy warns that the module, imported by the tests, is run again as __main__ - as intended here
        warnings.filterwarnings('ignore', message=f"'{name}' found in sys.modules", category=RuntimeWarning)
        code = 0
        try:
            runpy.run_module(name, run_name='__main__')
        except SystemExit as error:
            code = error.code
    return code, stdout.getvalue()
