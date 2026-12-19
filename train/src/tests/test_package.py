# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train
"""

import os
import re
import unittest
import unittest.mock

import torch

from picohear_train import training_device


# The training directory (train/)
TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPackage(unittest.TestCase):

    def test_training_device(self):
        with unittest.mock.patch('torch.backends.mps.is_available', return_value=True):
            self.assertEqual(training_device(), torch.device('mps'))
        with unittest.mock.patch('torch.backends.mps.is_available', return_value=False):
            self.assertEqual(training_device(), torch.device('cpu'))

    def test_requirements(self):
        # The package's dependencies are pinned as requirements.txt pins them
        with open(os.path.join(TRAIN_DIR, 'requirements.txt'), encoding='utf-8') as file:
            requirements = {line.strip() for line in file if line.strip() and not line.startswith('#')}
        with open(os.path.join(TRAIN_DIR, 'pyproject.toml'), encoding='utf-8') as file:
            dependencies = {match.replace(' ', '') for match in re.findall(r'^    "([^"]+)"', file.read(), re.MULTILINE)}
        self.assertEqual(dependencies, requirements)
