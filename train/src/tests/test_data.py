# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.data
"""

import os
import tempfile
import unittest

import numpy

from picohear_train.data import CLASSES, PAD, PHONE_CLASS, PHONES, batches, load_clips, padded_length, read_wav

from .helpers import write_manifest, write_wav


class TestData(unittest.TestCase):

    def test_padded_length(self):
        self.assertEqual(padded_length(1), PAD)
        self.assertEqual(padded_length(PAD), PAD)
        self.assertEqual(padded_length(PAD + 1), 2 * PAD)

    def test_phones(self):
        self.assertEqual(len(PHONES), 39)
        self.assertEqual(CLASSES, 40)
        self.assertEqual(PHONE_CLASS['AA'], 1)
        self.assertEqual(PHONE_CLASS['ZH'], 39)

    def test_read_wav(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Its data chunk, after a chunk of odd size (padded to even)
            path = os.path.join(temp_dir, 'a.wav')
            write_wav(path, [1, -2, 3], extra=[(b'LIST', b'abc')])
            self.assertEqual(read_wav(path).tolist(), [1, -2, 3])
            self.assertEqual(read_wav(path).dtype, numpy.int16)

    def test_read_wav_no_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, 'a.wav')
            with open(path, 'wb') as file:
                file.write(b'RIFF\x04\x00\x00\x00WAVEfmt \x00\x00\x00\x00')
            with self.assertRaises(ValueError) as context:
                read_wav(path)
            self.assertEqual(str(context.exception), f'{path}: no data chunk')

    def test_load_clips(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = write_manifest(temp_dir, [
                {'path': 'a/1.wav', 'split': 'train'},
                {'path': 'a/2.wav', 'split': 'val', 'phones': 'B AY'},
                {'path': 'a/3.wav', 'split': 'dev'}
            ])
            clips = load_clips(manifest, 'split', {'train', 'val'})
            self.assertEqual([clip['path'] for clip in clips], ['a/1.wav', 'a/2.wav'])
            self.assertEqual(clips[0]['labels'], [PHONE_CLASS['HH'], PHONE_CLASS['AH'], PHONE_CLASS['L'], PHONE_CLASS['OW']])
            self.assertEqual(clips[1]['labels'], [PHONE_CLASS['B'], PHONE_CLASS['AY']])
            self.assertEqual(len(clips[0]['audio']), 8000)

    def test_batches(self):
        # Similar lengths together, shortest first - up to two items ([3, 0], [4, 2]), or up to 2.5 seconds ([5], [1])
        clips = [{'audio': numpy.zeros(int(16000 * seconds))} for seconds in [1, 4, 1.2, 0.5, 1.1, 2]]
        result = batches(clips, 2.5, 2, 0)
        self.assertEqual(sorted(result), [[1], [3, 0], [4, 2], [5]])
        self.assertEqual(batches(clips, 2.5, 2, 0), result)
        self.assertEqual(sorted(batches(clips, 100, 3, 1)), [[2, 5, 1], [3, 0, 4]])
        self.assertEqual(batches([], 2.5, 2, 0), [])
