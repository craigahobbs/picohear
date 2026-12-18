# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

# The training speech's variation, generated on the GPU a batch at a time - what a voice, room, and microphone do to
# speech that the synthetic voices don't:
#
# - speed - 0.85 to 1.15 (pitch and tempo together, as a faster talker or a smaller speaker)
# - silence - 0 to 0.6 s before and after (a voice detector's lead-in and end-of-speech wait)
# - other talkers - a fifth: another clip of the batch underneath, 10 to 30 dB down (babble, a TV)
# - reverb - half the clips: a synthetic room (RT60 0.1 to 0.7 s, direct-to-reverberant ratio -3 to 15 dB)
# - noise - white, pink, or brown: half the clips at 5 to 40 dB SNR, the rest a microphone's floor (45 to 70 dB)
# - the microphone's band - a third: a low-pass at 3.4 to 7 kHz (a phone or a cheap microphone); a third: a high-pass at
#   100 to 300 Hz
# - vocal tract length - the mel bands' edges scaled 0.88 to 1.12 (features.filterbank)

import math

import torch
import torch.nn.functional as functional

from .features import SAMPLE_RATE, filterbank


WARPS = [0.88 + 0.01 * ix for ix in range(25)]


# The filterbanks of the vocal tract length warps (len(WARPS) x BANDS x bins)
def warp_banks(device):
    return torch.stack([filterbank(warp) for warp in WARPS]).to(device)


# Augment a batch of audio (batch x samples, lengths) - returns the new audio, lengths, and each item's filterbank
def augment(audio, lengths, banks, generator):
    device = audio.device
    batch = audio.shape[0]
    uniform = lambda low, high: low + (high - low) * torch.rand(1, generator=generator).item()

    # Speed: each item resampled (linear interpolation)
    items = []
    for ix in range(batch):
        clip = audio[ix, :lengths[ix]]
        speed = uniform(0.85, 1.15)
        size = max(1, int(clip.shape[0] / speed))
        items.append(functional.interpolate(clip[None, None, :], size=size, mode='linear', align_corners=False)[0, 0])

    # Silence before and after
    for ix, clip in enumerate(items):
        before = int(uniform(0, 0.6) * SAMPLE_RATE)
        after = int(uniform(0, 0.6) * SAMPLE_RATE)
        items[ix] = torch.cat([torch.zeros(before, device=device), clip, torch.zeros(after, device=device)])

    # The room - another talker underneath, reverb, and noise - then the microphone's band
    out_lengths = torch.tensor([item.shape[0] for item in items], device=device)
    out = torch.zeros(batch, int(out_lengths.max()), device=device)
    for ix, clip in enumerate(items):
        size = clip.shape[0]
        power = (clip ** 2).mean() + 1e-9
        if torch.rand(1, generator=generator).item() < 0.2:
            other = items[(ix + 1) % batch]
            other = torch.cat([other, torch.zeros(max(0, size - other.shape[0]), device=device)])[:size]
            clip = clip + other * torch.sqrt(power / ((other ** 2).mean() + 1e-9) / (10 ** (uniform(10, 30) / 10)))
        if torch.rand(1, generator=generator).item() < 0.5:
            # The room's impulse response: the direct sound, then a tail decaying 60 dB in RT60, its energy set by the
            # direct-to-reverberant ratio (a close microphone about 15 dB, a far one about -3 dB)
            rt60 = uniform(0.1, 0.7)
            taps = int(rt60 * SAMPLE_RATE)
            times = torch.arange(taps, device=device) / SAMPLE_RATE
            tail = torch.randn(taps, device=device) * torch.exp(-6.9 * times / rt60)
            tail[0] = 0
            response = tail * torch.sqrt(10 ** (-uniform(-3, 15) / 10) / ((tail ** 2).sum() + 1e-9))
            response[0] = 1
            fft_size = 1 << math.ceil(math.log2(size + taps))
            clip = torch.fft.irfft(torch.fft.rfft(clip, fft_size) * torch.fft.rfft(response, fft_size), fft_size)[:size]
        noise = torch.randn(size, device=device)
        color = torch.rand(1, generator=generator).item()
        if color < 2 / 3:
            spectrum = torch.fft.rfft(noise)
            spectrum[1:] /= torch.arange(1, spectrum.shape[0], device=device).float() ** (0.5 if color < 1 / 3 else 1.0)
            noise = torch.fft.irfft(spectrum, size)
        snr = uniform(5, 40) if torch.rand(1, generator=generator).item() < 0.5 else uniform(45, 70)
        clip = clip + noise * torch.sqrt(power / ((noise ** 2).mean() + 1e-9) / (10 ** (snr / 10)))
        band = torch.rand(1, generator=generator).item()
        if band < 2 / 3:
            spectrum = torch.fft.rfft(clip)
            hertz = torch.arange(spectrum.shape[0], device=device) * SAMPLE_RATE / size
            spectrum[(hertz > uniform(3400, 7000)) if band < 1 / 3 else (hertz < uniform(100, 300))] = 0
            clip = torch.fft.irfft(spectrum, size)
        out[ix, :size] = clip

    # Vocal tract length: each item's filterbank
    choices = torch.randint(len(WARPS), (batch,), generator=generator)
    return out, out_lengths, banks[choices.to(device)]
