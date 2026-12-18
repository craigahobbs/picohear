# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

# The front end: 16 kHz audio to log-mel frames - 32 ms (512-sample) Hann windows every 10 ms (the first window at the
# first sample, a frame for each window that fits - no padding, so a stream computes the same frames), 80 mel bands from
# 60 to 7600 Hz,
# each band's mean over the utterance removed (a microphone's or room's fixed coloring is a constant in the log spectrum)

import math

import torch


SAMPLE_RATE = 16000
WINDOW = 512
HOP = 160
FFT = WINDOW
BANDS = 80
LOW_HZ = 60
HIGH_HZ = 7600


# The mel scale (HTK)
def mel(hz):
    return 2595 * math.log10(1 + hz / 700)


def mel_hz(value):
    return 700 * (10 ** (value / 2595) - 1)


# The mel filterbank (BANDS x FFT // 2 + 1) - its band edges scaled by warp (a vocal tract length warp: above 1, the
# bands sit higher, as a shorter tract's formants do)
def filterbank(warp=1.0):
    edges = [mel_hz(mel(LOW_HZ) + (mel(HIGH_HZ) - mel(LOW_HZ)) * ix / (BANDS + 1)) * warp for ix in range(BANDS + 2)]
    bins = torch.arange(FFT // 2 + 1, dtype=torch.float64) * SAMPLE_RATE / FFT
    bank = torch.zeros(BANDS, FFT // 2 + 1, dtype=torch.float64)
    for band in range(BANDS):
        low, center, high = edges[band], edges[band + 1], edges[band + 2]
        rising = (bins - low) / (center - low)
        falling = (high - bins) / (high - center)
        bank[band] = torch.clamp(torch.minimum(rising, falling), min=0)
    return bank.float()


# The cepstral smoothing (BANDS x BANDS) - keeps a frame's first `keep` cepstral coefficients (its spectral envelope: the
# vocal tract's formants, which say the phone) and drops the rest (the voice's pitch harmonics, which don't)
def smoothing(keep):
    index = torch.arange(BANDS, dtype=torch.float64)
    dct = torch.cos(math.pi / BANDS * (index[None, :] + 0.5) * index[:, None]) * math.sqrt(2 / BANDS)
    dct[0] /= math.sqrt(2)
    return (dct[:keep].T @ dct[:keep]).float()


# Log-mel frames (batch x BANDS x frames) of audio (batch x samples) - banks is one filterbank, or one per item (batch x
# BANDS x bins); lengths (samples) mask each item's padding out of its band means; smooth is an optional cepstral
# smoothing. Returns the frames and their counts.
def log_mel(audio, lengths, banks, smooth=None):
    window = torch.hann_window(WINDOW, device=audio.device)
    spectrum = torch.stft(audio, FFT, HOP, WINDOW, window, center=False, return_complex=True)
    power = spectrum.real ** 2 + spectrum.imag ** 2
    frames = torch.log(torch.matmul(banks, power) + 1e-6)
    if smooth is not None:
        frames = torch.matmul(smooth, frames)
    counts = torch.div(lengths - WINDOW, HOP, rounding_mode='floor') + 1
    mask = (torch.arange(frames.shape[2], device=audio.device)[None, :] < counts[:, None]).float()
    means = (frames * mask[:, None, :]).sum(dim=2) / counts[:, None]
    return (frames - means[:, :, None]) * mask[:, None, :], counts
