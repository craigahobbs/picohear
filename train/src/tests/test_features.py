# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.features
"""

import math
import unittest

import torch

from picohear_train.features import BANDS, FFT, HIGH_HZ, LOW_HZ, SAMPLE_RATE, filterbank, log_mel, mel, mel_hz, smoothing


class TestFeatures(unittest.TestCase):

    def test_mel(self):
        self.assertEqual(mel(0), 0)
        self.assertAlmostEqual(mel(700), 2595 * math.log10(2))
        self.assertAlmostEqual(mel_hz(mel(1000)), 1000)

    def test_filterbank(self):
        bank = filterbank()
        self.assertEqual(bank.shape, (BANDS, FFT // 2 + 1))
        self.assertEqual(bank.dtype, torch.float32)
        self.assertTrue(bool((bank >= 0).all()) and bool((bank <= 1).all()))

        # Each band has weight, from LOW_HZ (the first band's start) to HIGH_HZ (the last band's end)
        self.assertTrue(bool((bank.sum(dim=1) > 0).all()))
        hertz = torch.arange(FFT // 2 + 1) * SAMPLE_RATE / FFT
        self.assertGreater(float(hertz[bank[0] > 0].min()), LOW_HZ)
        self.assertLess(float(hertz[bank[-1] > 0].max()), HIGH_HZ)

        # A warp above 1 moves the bands higher
        warped = filterbank(1.1)
        self.assertGreater(int(warped[40].argmax()), int(bank[40].argmax()))

    def test_smoothing(self):
        # All the cepstral coefficients kept - no change
        self.assertTrue(torch.allclose(smoothing(BANDS), torch.eye(BANDS), atol=1e-5))

        # The first few kept - a projection
        smooth = smoothing(10)
        self.assertTrue(torch.allclose(smooth @ smooth, smooth, atol=1e-5))
        self.assertTrue(torch.allclose(smooth, smooth.T))
        self.assertAlmostEqual(float(torch.trace(smooth)), 10, places=4)

    def test_log_mel(self):
        torch.manual_seed(1)
        audio = torch.randn(2, 8000)
        audio[1, 4000:] = 0
        lengths = torch.tensor([8000, 4000])
        frames, counts = log_mel(audio, lengths, filterbank())
        self.assertEqual(counts.tolist(), [47, 22])
        self.assertEqual(frames.shape, (2, BANDS, 47))

        # Each item's band means removed, and its frames past its end zero
        self.assertTrue(torch.allclose(frames[0].mean(dim=1), torch.zeros(BANDS), atol=1e-4))
        self.assertTrue(torch.allclose(frames[1, :, :22].mean(dim=1), torch.zeros(BANDS), atol=1e-4))
        self.assertEqual(float(frames[1, :, 22:].abs().sum()), 0)

        # An item's frames are its own (the shorter item alone)
        alone, _ = log_mel(audio[1:, :4000], lengths[1:], filterbank())
        self.assertTrue(torch.allclose(alone[0], frames[1, :, :22], atol=1e-4))

        # A filterbank per item, and a cepstral smoothing
        per_item, _ = log_mel(audio, lengths, torch.stack([filterbank(), filterbank()]))
        self.assertTrue(torch.allclose(per_item, frames))
        smoothed, _ = log_mel(audio, lengths, filterbank(), smoothing(BANDS))
        self.assertTrue(torch.allclose(smoothed, frames, atol=1e-3))
        smoothed, _ = log_mel(audio, lengths, filterbank(), smoothing(5))
        self.assertFalse(torch.allclose(smoothed, frames, atol=1e-3))
