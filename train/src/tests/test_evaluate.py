# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.evaluate
"""

import os
import tempfile
import unittest

from picohear_train import evaluate

from .helpers import run_main, run_module, write_checkpoint, write_manifests


class TestEvaluate(unittest.TestCase):

    def test_main(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            speech, test, people = write_manifests(temp_dir)
            model = os.path.join(temp_dir, 'best.pt')
            write_checkpoint(model)

            # Each measurement set's phone error rate - people's dev split too
            lines = run_main(evaluate, [model, speech, test, people]).splitlines()
            self.assertEqual(lines[0], f'{model} (epoch 2)')
            self.assertEqual([line.split()[0] for line in lines[1:]],
                             ['val', 'val-voice', 'test-general', 'test-commands', 'test-human', 'people-dev'])
            self.assertRegex(lines[1], r'^  val            PER  *\d+\.\d% \(1 clips\)$')

            # Without people's speech, and a smoothed model's
            write_checkpoint(model, cepstra=10)
            lines = run_main(evaluate, [model, speech, test]).splitlines()
            self.assertEqual([line.split()[0] for line in lines[1:]], ['val', 'val-voice', 'test-general', 'test-commands', 'test-human'])

    def test_main_module(self):
        code, stdout = run_module('picohear_train.evaluate', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('usage: python -m picohear_train.evaluate', stdout)
