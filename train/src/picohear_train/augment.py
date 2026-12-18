# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

# The training speech's variation, generated on the GPU a batch at a time - what a voice, room, and microphone do to
# speech that the synthetic voices don't:
#
# - speed - 0.85 to 1.15 (pitch and tempo together, as a faster talker or a smaller speaker)
# - vocal tract length - the mel bands' edges scaled 0.88 to 1.12 (features.filterbank)
# - reverb - half the clips: a synthetic room (exponentially decaying noise, RT60 0.1 to 0.7 s)
# - noise - half the clips: white or pink noise at 5 to 40 dB SNR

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

    # Reverb and noise
    out_lengths = torch.tensor([item.shape[0] for item in items], device=device)
    out = torch.zeros(batch, int(out_lengths.max()), device=device)
    for ix, clip in enumerate(items):
        size = clip.shape[0]
        if torch.rand(1, generator=generator).item() < 0.5:
            rt60 = uniform(0.1, 0.7)
            taps = int(rt60 * SAMPLE_RATE)
            times = torch.arange(taps, device=device) / SAMPLE_RATE
            response = torch.randn(taps, device=device, generator=None) * torch.exp(-6.9 * times / rt60) * uniform(0.1, 0.5)
            response[0] = 1
            fft_size = 1 << math.ceil(math.log2(size + taps))
            wet = torch.fft.irfft(torch.fft.rfft(clip, fft_size) * torch.fft.rfft(response, fft_size), fft_size)[:size]
            clip = wet * (clip.abs().max() / (wet.abs().max() + 1e-9))
        if torch.rand(1, generator=generator).item() < 0.5:
            noise = torch.randn(size, device=device)
            if torch.rand(1, generator=generator).item() < 0.5:
                spectrum = torch.fft.rfft(noise)
                spectrum[1:] /= torch.sqrt(torch.arange(1, spectrum.shape[0], device=device).float())
                noise = torch.fft.irfft(spectrum, size)
            snr = uniform(5, 40)
            signal_power = (clip ** 2).mean() + 1e-9
            noise = noise * torch.sqrt(signal_power / ((noise ** 2).mean() + 1e-9) / (10 ** (snr / 10)))
            clip = clip + noise
        out[ix, :size] = clip

    # Vocal tract length: each item's filterbank
    choices = torch.randint(len(WARPS), (batch,), generator=generator)
    return out, out_lengths, banks[choices.to(device)]
