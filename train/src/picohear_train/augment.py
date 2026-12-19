# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The training speech's variation, generated on the GPU a batch at a time - what a voice, room, and microphone do to
speech that the synthetic voices don't:

- speed - 0.85 to 1.15 (pitch and tempo together, as a faster talker or a smaller speaker)
- silence - 0 to 0.6 s before and after (a voice detector's lead-in and end-of-speech wait)
- other talkers - a fifth: another clip of the batch underneath, 10 to 30 dB down (babble, a TV)
- reverb - half the clips: a synthetic room (RT60 0.1 to 0.7 s, direct-to-reverberant ratio -3 to 15 dB)
- noise - white, pink, or brown: half the clips at 5 to 40 dB SNR, the rest a microphone's floor (45 to 70 dB)
- the microphone's band - a third: a low-pass at 3.4 to 7 kHz (a phone or a cheap microphone); a third: a high-pass at
  100 to 300 Hz
- vocal tract length - the mel bands' edges scaled 0.88 to 1.12 (features.filterbank)
"""

import math

import torch
from .data import padded_length
from .features import SAMPLE_RATE, filterbank


WARPS = [0.88 + 0.01 * ix for ix in range(25)]


# The filterbanks of the vocal tract length warps (len(WARPS) x BANDS x bins)
def warp_banks(device):
    return torch.stack([filterbank(warp) for warp in WARPS]).to(device)


# Augment a batch of audio (batch x samples, lengths) - returns the new audio, lengths, and each item's filterbank. The
# whole batch at once, its length a multiple of PAD (the GPU compiles each new shape - about 0.1 s)
def augment(audio, lengths, banks, generator):
    device = audio.device
    batch = audio.shape[0]

    # Each item's uniform random number from low to high, and whether each item's chance (a probability) comes up
    def uniform(low, high):
        return (low + (high - low) * torch.rand(batch, generator=generator)).to(device)

    def chance(probability):
        return (torch.rand(batch, generator=generator) < probability).float().to(device)

    # Speed and silence: each item's sample j is its speech at (j - before) * speed, linearly interpolated
    speed = uniform(0.85, 1.15)
    before = torch.floor(uniform(0, 0.6) * SAMPLE_RATE)
    spoken = torch.floor(lengths / speed)
    out_lengths = (before + spoken + torch.floor(uniform(0, 0.6) * SAMPLE_RATE)).long()
    size = padded_length(int(out_lengths.max()))
    position = (torch.arange(size, device=device)[None, :] - before[:, None]) * speed[:, None]
    inside = ((position >= 0) & (position < lengths[:, None] - 1)).float()
    position = position.clamp(0, audio.shape[1] - 2)
    index = position.long()
    fraction = position - index
    clip = (torch.gather(audio, 1, index) * (1 - fraction) + torch.gather(audio, 1, index + 1) * fraction) * inside
    valid = (torch.arange(size, device=device)[None, :] < out_lengths[:, None]).float()
    power = (clip ** 2).sum(dim=1) / spoken.clamp(min=1) + 1e-9

    # Another talker: the next item, 10 to 30 dB down
    gain = torch.sqrt(power / torch.roll(power, -1) / 10 ** (uniform(10, 30) / 10)) * chance(0.2)
    clip = clip + torch.roll(clip, -1, dims=0) * valid * gain[:, None]

    # Reverb: the room's impulse response - the direct sound, then a tail decaying 60 dB in RT60, its energy set by the
    # direct-to-reverberant ratio (a close microphone about 15 dB, a far one about -3 dB)
    taps = int(0.7 * SAMPLE_RATE)
    times = torch.arange(taps, device=device) / SAMPLE_RATE
    tail = torch.randn(batch, taps, device=device) * torch.exp(-6.9 * times[None, :] / uniform(0.1, 0.7)[:, None])
    tail[:, 0] = 0
    level = torch.sqrt(10 ** (-uniform(-3, 15) / 10) / ((tail ** 2).sum(dim=1) + 1e-9)) * chance(0.5)
    response = tail * level[:, None]
    response[:, 0] = 1
    fft_size = 1 << math.ceil(math.log2(size + taps))
    clip = torch.fft.irfft(torch.fft.rfft(clip, fft_size) * torch.fft.rfft(response, fft_size), fft_size)[:, :size] * valid

    # Noise: white, pink, or brown (power falling as 1, 1/f, 1/f^2); half at 5 to 40 dB SNR, the rest a microphone's floor
    spectrum = torch.fft.rfft(torch.randn(batch, size, device=device))
    slope = torch.randint(3, (batch,), generator=generator).float().to(device) * 0.5
    spectrum = spectrum / torch.arange(spectrum.shape[1], device=device).float().clamp(min=1)[None, :] ** slope[:, None]
    noise = torch.fft.irfft(spectrum, size) * valid
    noise_power = (noise ** 2).sum(dim=1) / out_lengths + 1e-9
    snr = torch.where(chance(0.5) > 0, uniform(5, 40), uniform(45, 70))
    clip = clip + noise * torch.sqrt(power / noise_power / 10 ** (snr / 10))[:, None]

    # The microphone's band: a third low-passed at 3.4 to 7 kHz, a third high-passed at 100 to 300 Hz
    spectrum = torch.fft.rfft(clip)
    hertz = torch.arange(spectrum.shape[1], device=device)[None, :] * SAMPLE_RATE / size
    band = torch.rand(batch, generator=generator).to(device)[:, None]
    cut = ((band < 1 / 3) & (hertz > uniform(3400, 7000)[:, None])) | \
        ((band >= 1 / 3) & (band < 2 / 3) & (hertz < uniform(100, 300)[:, None]))
    clip = torch.fft.irfft(spectrum * (~cut).float(), size) * valid

    # Vocal tract length: each item's filterbank
    choices = torch.randint(len(WARPS), (batch,), generator=generator)
    return clip, out_lengths, banks[choices.to(device)]
