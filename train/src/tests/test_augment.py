# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The tests of picohear_train.augment
"""

import unittest

import torch

from picohear_train.augment import WARPS, augment, warp_banks
from picohear_train.data import PAD
from picohear_train.features import BANDS, FFT, SAMPLE_RATE, filterbank


# Augment a batch, seeded - (audio, lengths, item banks)
def seeded_augment(audio, lengths, banks, seed):
    torch.manual_seed(seed)
    return augment(audio, lengths, banks, torch.Generator().manual_seed(seed))


class TestAugment(unittest.TestCase):

    def test_warp_banks(self):
        banks = warp_banks(torch.device('cpu'))
        self.assertEqual(banks.shape, (len(WARPS), BANDS, FFT // 2 + 1))
        self.assertAlmostEqual(WARPS[12], 1)
        self.assertTrue(torch.allclose(banks[12], filterbank()))

    def test_augment(self):
        torch.manual_seed(2)
        lengths = torch.tensor([8000, 10000, 6000])
        audio = torch.randn(3, PAD) * 0.1 * (torch.arange(PAD)[None, :] < lengths[:, None])
        banks = warp_banks(torch.device('cpu'))
        out, out_lengths, item_banks = seeded_augment(audio, lengths, banks, 5)

        # Each item's length: its speech at 0.85 to 1.15 times speed, and 0 to 0.6 s of silence before and after
        self.assertEqual(out.shape[0], 3)
        self.assertEqual(out.shape[1] % PAD, 0)
        self.assertEqual(out.shape[1], -(-int(out_lengths.max()) // PAD) * PAD)
        self.assertTrue(bool((out_lengths >= torch.floor(lengths / 1.15)).all()))
        self.assertTrue(bool((out_lengths <= lengths / 0.85 + 1.2 * SAMPLE_RATE).all()))
        self.assertTrue(bool(torch.isfinite(out).all()))
        for row, length in enumerate(out_lengths.tolist()):
            self.assertEqual(float(out[row, length:].abs().sum()), 0)
            self.assertGreater(float(out[row, :length].abs().sum()), 0)

        # Each item's filterbank is a warp's
        self.assertEqual(item_banks.shape, (3, BANDS, FFT // 2 + 1))
        for bank in item_banks:
            self.assertTrue(any(torch.equal(bank, warp) for warp in banks))

        # The same seeds, the same variation; others, another
        again, again_lengths, _ = seeded_augment(audio, lengths, banks, 5)
        self.assertTrue(torch.equal(again, out) and torch.equal(again_lengths, out_lengths))
        _, other_lengths, _ = seeded_augment(audio, lengths, banks, 6)
        self.assertFalse(torch.equal(other_lengths, out_lengths))
