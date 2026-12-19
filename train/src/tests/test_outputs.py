# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.outputs
"""

import json
import os
import tempfile
import unittest

import numpy
import torch

from picohear_train import outputs
from picohear_train.data import CLASSES, load_clips
from picohear_train.features import filterbank, log_mel, smoothing

from .helpers import run_main, run_module, write_checkpoint, write_manifests


class TestOutputs(unittest.TestCase):

    def test_main(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            speech, _, _ = write_manifests(temp_dir)
            for cepstra in (0, 10):
                model_path = os.path.join(temp_dir, 'best.pt')
                model = write_checkpoint(model_path, cepstra=cepstra)
                out = os.path.join(temp_dir, f'outputs-{cepstra}')
                stdout = run_main(outputs, [model_path, speech, 'split', 'train', out])
                self.assertEqual(stdout, f'{out}: 3 clips, 82 frames\n')

                # Each clip's frames, in the manifest's order - its log-probabilities as the model computes them alone
                with open(f'{out}.json', encoding='utf-8') as file:
                    index = json.load(file)
                self.assertEqual(index, [
                    {'path': 'a/1.wav', 'voice': 'a', 'text': 'hello there', 'frames': 24},
                    {'path': 'a/2.wav', 'voice': 'a', 'text': 'hello there', 'frames': 24},
                    {'path': 'b/3.wav', 'voice': 'b', 'text': 'hello there', 'frames': 34}
                ])
                all_outputs = numpy.fromfile(f'{out}.bin', dtype=numpy.float32).reshape(-1, CLASSES)
                clip = load_clips(speech, 'split', {'train'})[2]
                audio = torch.from_numpy(clip['audio'].astype('float32') / 32768)[None, :]
                with torch.no_grad():
                    frames, counts = log_mel(audio, torch.tensor([audio.shape[1]]), filterbank(), smoothing(cepstra) if cepstra else None)
                    expected = model(frames, counts)[0].numpy()
                self.assertTrue(numpy.allclose(all_outputs[48:], expected, atol=1e-4))

    def test_main_module(self):
        code, stdout = run_module('picohear_train.outputs', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('usage: python -m picohear_train.outputs', stdout)
