# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.train
"""

import json
import os
import tempfile
import unittest
import unittest.mock

import numpy
import torch
from torch import nn
from torch.nn import functional

from picohear_train import train as train_module
from picohear_train.data import CLASSES, PAD, PHONE_CLASS
from picohear_train.features import filterbank
from picohear_train.model import Hearer
from picohear_train.train import (
    batch_audio, device_rng_state, edit_distance, greedy, phone_error_rate, set_device_rng_state, short_averages, spec_augment
)

from .helpers import CHANNELS, run_main, run_module, write_manifests


# A model that hears every clip as "HH AH L OW" - its first four frames those phones, the rest blank - and records
# whether it was called in evaluation mode
class Hello(nn.Module):

    def __init__(self):
        super().__init__()
        self.evaluated = []

    def forward(self, frames, counts):
        self.evaluated.append(not self.training)
        log_probs = torch.full((frames.shape[0], int(counts.max() + 1) // 2, CLASSES), -10.0)
        log_probs[:, :, 0] = 0
        for frame, phone in enumerate(['HH', 'AH', 'L', 'OW']):
            log_probs[:, frame, 0] = -10
            log_probs[:, frame, PHONE_CLASS[phone]] = 0
        return log_probs


class TestTrain(unittest.TestCase):

    def test_batch_audio(self):
        clips = [{'audio': numpy.array([16384, -32768], dtype=numpy.int16)}, {'audio': numpy.array([100], dtype=numpy.int16)}]
        audio, lengths = batch_audio(clips, [1, 0], torch.device('cpu'))
        self.assertEqual(audio.shape, (2, PAD))
        self.assertEqual(lengths.tolist(), [1, 2])
        self.assertEqual(audio[0, :2].tolist(), [100 / 32768, 0])
        self.assertEqual(audio[1, :3].tolist(), [0.5, -1, 0])

    def test_spec_augment(self):
        frames = torch.ones(2, 80, 300)
        counts = torch.tensor([300, 50])
        out = spec_augment(frames, counts, torch.Generator().manual_seed(1))
        self.assertIs(out, frames)

        # Two frequency masks of up to 10 bands each, and a time mask of up to 8 frames per 100 frames (at least one)
        for row, count in enumerate(counts.tolist()):
            masked_bands = int((frames[row].sum(dim=1) == 0).sum())
            masked_frames = int((frames[row, :, :count].sum(dim=0) == 0).sum())
            self.assertLessEqual(masked_bands, 20)
            self.assertLessEqual(masked_frames, 8 * max(1, count // 100))
        self.assertGreater(float((frames == 0).sum()), 0)

    def test_short_averages(self):
        torch.manual_seed(12)
        counts = torch.tensor([800, 501, 120, 20] * 50)
        mask = (torch.arange(800)[None, :] < counts[:, None]).float()[:, None, :]
        frames = torch.randn(200, 4, 800) * mask
        frames = (frames - frames.sum(dim=2, keepdim=True) / counts[:, None, None]) * mask

        # No short averages - the frames, and every output frame averaged
        same, averaged = short_averages(frames, counts, 0)
        self.assertTrue(torch.allclose(same, frames, atol=1e-5))
        self.assertTrue(torch.equal(averaged, mask[:, :, ::2]))

        # Every utterance's - 30 to 200 frames of it (all of a shorter one), one after another, their band means removed
        short, averaged = short_averages(frames, counts, 1)
        self.assertEqual(averaged.shape, (200, 1, 400))
        self.assertTrue(torch.equal(averaged * mask[:, :, ::2], averaged))
        sizes = averaged[:, 0].sum(dim=1)
        self.assertTrue(torch.equal(sizes[3::4], torch.full((50,), 10.0)))
        self.assertTrue(((sizes >= 15) & (sizes <= 100))[counts > 20].all())
        self.assertGreater(len(set(sizes[0::4].tolist())), 20)
        edges = torch.diff(functional.pad(averaged[:, 0], (1, 1)), dim=1)
        self.assertTrue(torch.equal((edges == 1).sum(dim=1), torch.ones(200, dtype=torch.long)))
        self.assertEqual(float((short * (1 - mask)).abs().sum()), 0)
        self.assertTrue(torch.allclose(short[3::4], frames[3::4], atol=1e-5))
        offsets = (short - frames)[0]
        self.assertTrue(torch.allclose(offsets, offsets[:, :1].expand(4, 800), atol=1e-5))
        self.assertGreater(float(offsets.abs().max()), 0.01)

        # A share of them
        _, averaged = short_averages(frames, counts, 0.5)
        self.assertTrue(10 < int((averaged[0::4] != 1).any(dim=2).sum()) < 40)

    def test_edit_distance(self):
        self.assertEqual(edit_distance([], []), 0)
        self.assertEqual(edit_distance([1, 2, 3], []), 3)
        self.assertEqual(edit_distance([], [1, 2]), 2)
        self.assertEqual(edit_distance([1, 2, 3], [1, 3]), 1)
        self.assertEqual(edit_distance([1, 2, 3], [1, 4, 3, 5]), 2)

    def test_greedy(self):
        # Each frame's best class, repeats collapsed and blanks dropped - frames past the count ignored
        best = [1, 1, 0, 1, 2, 2, 0, 0, 3]
        log_probs = torch.nn.functional.one_hot(torch.tensor(best), 4).float().log()
        self.assertEqual(greedy(log_probs, 9), [1, 1, 2, 3])
        self.assertEqual(greedy(log_probs, 5), [1, 1, 2])
        self.assertEqual(greedy(log_probs[2:], 3), [1, 2])

    def test_phone_error_rate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            speech, _, _ = write_manifests(temp_dir)
            clips = train_module.load_clips(speech, 'split', {'train'})
            model = Hello()

            # "HH AH L OW" for the two clips that say it, "B AY" for the other - 4 errors in 10 phones
            rate = phone_error_rate(model, clips, filterbank(), None, torch.device('cpu'))
            self.assertAlmostEqual(rate, 4 / 10)
            self.assertEqual(model.evaluated, [True])
            self.assertTrue(model.training)

    def test_device_rng_state(self):
        self.assertIsNone(device_rng_state(torch.device('cpu')))
        with unittest.mock.patch('torch.mps.get_rng_state', return_value='state') as get_rng_state:
            self.assertEqual(device_rng_state(torch.device('mps')), 'state')
        get_rng_state.assert_called_once_with()

    def test_set_device_rng_state(self):
        with unittest.mock.patch('torch.mps.set_rng_state') as set_rng_state:
            set_device_rng_state(torch.device('cpu'), None)
            set_rng_state.assert_not_called()
            set_device_rng_state(torch.device('mps'), 'state')
            set_rng_state.assert_called_once_with('state')

    def test_main(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            speech, test, _ = write_manifests(temp_dir)
            run = os.path.join(temp_dir, 'run')
            args = [speech, test, run, '--epochs', '2', '--channels', str(CHANNELS), '--dilations', '1,2']

            # Two epochs, the second's phone error rates worse - best.pt is the first's (chosen by val-voice)
            rates = iter([0.5] * 5 + [0.6] * 5)
            with unittest.mock.patch.object(train_module, 'phone_error_rate', side_effect=lambda *args: next(rates)):
                stdout = run_main(train_module, args)
            self.assertIn('3 training clips (0.0 h)', stdout)
            self.assertIn('epoch 2: loss ', stdout)
            self.assertIn('PER val 60.0%, val-voice 60.0%, test-general 60.0%, test-commands 60.0%, test-human 60.0%', stdout)
            with open(os.path.join(run, 'log.jsonl'), encoding='utf-8') as file:
                entries = [json.loads(line) for line in file]
            self.assertEqual([entry['epoch'] for entry in entries], [1, 2])
            sets = {'val', 'val-voice', 'test-general', 'test-commands', 'test-human'}
            self.assertEqual(set(entries[0]), {'epoch', 'loss', *sets, 'seconds'})
            best = torch.load(os.path.join(run, 'best.pt'))
            self.assertEqual((best['epoch'], best['channels'], best['dilations'], best['cepstra']), (1, CHANNELS, (1, 2), 0))
            last = torch.load(os.path.join(run, 'last.pt'), weights_only=False)
            self.assertEqual((last['epoch'], last['best'], last['mps_rng']), (2, 0.5, None))
            self.assertFalse(os.path.exists(os.path.join(run, 'last.pt.tmp')))

            # Resumed after its last epoch, to a third (the phone error rates measured)
            stdout = run_main(train_module, args[:4] + ['3', '--resume'] + args[5:])
            self.assertIn('resumed after epoch 2', stdout)
            self.assertIn('epoch 3: loss ', stdout)
            self.assertNotIn('epoch 2: loss ', stdout)
            with open(os.path.join(run, 'log.jsonl'), encoding='utf-8') as file:
                self.assertEqual([json.loads(line)['epoch'] for line in file], [1, 2, 3])
            self.assertEqual(torch.load(os.path.join(run, 'last.pt'), weights_only=False)['epoch'], 3)

            # A new run in its directory
            with self.assertRaises(FileExistsError):
                run_main(train_module, args)

    def test_main_average_short_averages(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            speech, test, people = write_manifests(temp_dir)
            run = os.path.join(temp_dir, 'run')
            args = [speech, test, run, '--epochs', '2', '--channels', str(CHANNELS), '--dilations', '1,2,4', '--people', people,
                    '--seed', '2', '--average', '0.5', '--short-averages', '0.8']

            # The average is measured (people-dev chooses), and the unaveraged network on people-dev, too - six sets and the
            # unaveraged an epoch, the second epoch's better
            rates = iter([0.5] * 7 + [0.4] * 7)
            with unittest.mock.patch.object(train_module, 'phone_error_rate', side_effect=lambda *args: next(rates)):
                stdout = run_main(train_module, args)
            self.assertIn('people-dev unaveraged ', stdout)
            with open(os.path.join(run, 'log.jsonl'), encoding='utf-8') as file:
                entries = [json.loads(line) for line in file]
            self.assertIn('unaveraged', entries[0])

            # The best epoch is the average's - a plain network's weights
            best = torch.load(os.path.join(run, 'best.pt'))
            last = torch.load(os.path.join(run, 'last.pt'), weights_only=False)
            self.assertEqual(set(best['model']), set(Hearer(CLASSES, channels=CHANNELS, dilations=(1, 2, 4)).state_dict()))
            self.assertEqual((best['epoch'], entries[1]['unaveraged']), (2, 0.4))
            self.assertGreater(last['average']['n_averaged'].item(), 0)
            average = {name[len('module.'):]: value for name, value in last['average'].items() if name.startswith('module.')}
            self.assertTrue(torch.equal(best['model']['output.weight'], average['output.weight']))
            self.assertFalse(torch.equal(last['model']['output.weight'], average['output.weight']))

            # Resumed - the average goes on
            stdout = run_main(train_module, args[:4] + ['3', '--resume'] + args[5:])
            self.assertIn('resumed after epoch 2', stdout)
            self.assertIn('epoch 3: loss ', stdout)

            # Averaged while quantized
            run = os.path.join(temp_dir, 'quantized')
            stdout = run_main(train_module, [speech, test, run, '--epochs', '1', '--channels', str(CHANNELS), '--dilations', '1,2',
                                             '--bits', '4', '--average', '0.9'])
            self.assertIn('val-voice unaveraged ', stdout)
            best = torch.load(os.path.join(run, 'best.pt'))
            self.assertEqual(set(best['model']), set(Hearer(CLASSES, channels=CHANNELS, dilations=(1, 2)).state_dict()))

    def test_main_init(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            speech, test, people = write_manifests(temp_dir)

            # A trained model's weights (and shape), quantized - people's speech alone, its dev split choosing the best
            # epoch - smoothed to 10 cepstral coefficients
            torch.manual_seed(8)
            init = os.path.join(temp_dir, 'init.pt')
            torch.save({'model': Hearer(CLASSES, channels=CHANNELS, dilations=(1, 2, 4)).state_dict(), 'channels': CHANNELS,
                        'dilations': (1, 2, 4), 'cepstra': 0, 'epoch': 5}, init)
            run = os.path.join(temp_dir, 'quantized')
            stdout = run_main(train_module, [speech, test, run, '--epochs', '1', '--init', init, '--bits', '4', '--people', people,
                                             '--synthetic', '0', '--cepstra', '10'])
            self.assertIn('1 training clips', stdout)
            self.assertIn('people-dev ', stdout)
            best = torch.load(os.path.join(run, 'best.pt'))
            self.assertEqual((best['epoch'], best['channels'], best['dilations'], best['cepstra']), (1, CHANNELS, (1, 2, 4), 10))

            # Its weights are a plain network's - on the 4-bit grid
            plain = Hearer(CLASSES, channels=CHANNELS, dilations=(1, 2, 4))
            plain.load_state_dict(best['model'])
            weight = best['model']['output.weight'].reshape(CLASSES, -1)
            scales = (weight.abs().amax(dim=1, keepdim=True) / 7).half().float()
            self.assertTrue(torch.allclose(weight / scales, (weight / scales).round(), atol=1e-3))

    def test_main_module(self):
        code, stdout = run_module('picohear_train.train', ['--help'])
        self.assertEqual(code, 0)
        self.assertIn('usage: python -m picohear_train.train', stdout)
