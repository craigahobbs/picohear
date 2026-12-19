# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The clips - their manifests (tools/speech.js, tools/testset.js), their 16 kHz audio, and their phones - and batches
"""

import json
import os
import random

import numpy


# The phones (ARPAbet, PicoVox's G2P - no stress); class 0 is CTC's blank
# A batch's audio is padded to a multiple of PAD samples (about a second) - the GPU compiles each new shape (about 0.1
# s), so a few shapes, not one a batch
PAD = 16384


def padded_length(samples):
    return -(-samples // PAD) * PAD


PHONES = [
    'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'B', 'CH', 'D', 'DH', 'EH', 'ER', 'EY', 'F', 'G', 'HH', 'IH', 'IY', 'JH', 'K',
    'L', 'M', 'N', 'NG', 'OW', 'OY', 'P', 'R', 'S', 'SH', 'T', 'TH', 'UH', 'UW', 'V', 'W', 'Y', 'Z', 'ZH'
]
CLASSES = len(PHONES) + 1
PHONE_CLASS = {phone: ix + 1 for ix, phone in enumerate(PHONES)}


# A 16-bit mono WAV file's samples (int16) - its data chunk, found by walking the chunks
def read_wav(path):
    with open(path, 'rb') as file:
        data = file.read()
    offset = 12
    while offset + 8 <= len(data):
        chunk, size = data[offset:offset + 4], int.from_bytes(data[offset + 4:offset + 8], 'little')
        if chunk == b'data':
            return numpy.frombuffer(data[offset + 8:offset + 8 + size], dtype=numpy.int16)
        offset += 8 + size + (size & 1)
    raise ValueError(f'{path}: no data chunk')


# A manifest's clips (of the given splits or sets) - each its manifest fields, its audio, and its phone classes
def load_clips(manifest, field, values):
    directory = os.path.dirname(manifest)
    clips = []
    with open(manifest, encoding='utf-8') as file:
        for line in file:
            clip = json.loads(line)
            if clip[field] in values:
                clip['audio'] = read_wav(os.path.join(directory, clip['path']))
                clip['labels'] = [PHONE_CLASS[phone] for phone in clip['phones'].split() if phone != '|']
                clips.append(clip)
    return clips


# Batches of clips (lists of indexes) - similar lengths together, up to max_seconds of audio or max_items clips, shuffled
def batches(clips, max_seconds, max_items, seed):
    order = sorted(range(len(clips)), key=lambda ix: len(clips[ix]['audio']))
    result = []
    current = []
    for ix in order:
        seconds = len(clips[ix]['audio']) / 16000
        if current and (len(current) + 1 > max_items or (len(current) + 1) * seconds > max_seconds):
            result.append(current)
            current = []
        current.append(ix)
    if current:
        result.append(current)
    random.Random(seed).shuffle(result)
    return result
