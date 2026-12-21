# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
The training: CTC on the phones of the synthetic speech, augmented (augment.py), with SpecAugment's masks - and after
each epoch, the phone error rate (greedy CTC decoding) on held-out sentences (val), held-out voices (val-voice), and the
test sets' unseen voices (general sentences and bank commands). The best epoch by val-voice (or with --people,
people-dev) is kept (best.pt) - the test sets choose nothing. With --average, the weights' exponential moving average is
what is measured and kept; with --intermediate, a second CTC loss on the middle block's output (its output layer is the
training's alone) regularizes the network.

    python -m picohear_train.train <speech clips.jsonl> <test clips.jsonl> <run directory> [--epochs N] [--channels C]
"""

import argparse
import json
import math
import os
import time

import numpy
import torch
from torch import nn
from torch.nn import functional
from torch.optim import swa_utils

from . import training_device
from .augment import augment, warp_banks
from .data import CLASSES, batches, load_clips, padded_length
from .features import filterbank, log_mel, smoothing
from .model import DILATIONS, Hearer, output_frames, plain_state, quantize_weights


# A batch's audio (batch x samples, float - padded) and lengths on the device
def batch_audio(clips, indexes, device):
    lengths = torch.tensor([len(clips[ix]['audio']) for ix in indexes])
    audio = numpy.zeros((len(indexes), padded_length(int(lengths.max()))), dtype=numpy.int16)
    for row, ix in enumerate(indexes):
        audio[row, :len(clips[ix]['audio'])] = clips[ix]['audio']
    return torch.from_numpy(audio).to(device).float() / 32768, lengths.to(device)


# SpecAugment: two frequency masks of up to 10 bands, and a time mask of up to 80 ms per second of speech (a phone
# masked longer can't be heard - its label teaches guessing) - the masks made on the CPU and applied at once (a write to
# the GPU for each is slow)
def spec_augment(frames, counts, generator):
    bands = torch.zeros(frames.shape[0], frames.shape[1], 1, dtype=torch.bool)
    times = torch.zeros(frames.shape[0], 1, frames.shape[2], dtype=torch.bool)
    for row, count in enumerate(counts.tolist()):
        for _ in range(2):
            width = int(torch.randint(11, (1,), generator=generator))
            start = int(torch.randint(frames.shape[1] - width + 1, (1,), generator=generator))
            bands[row, start:start + width] = True
        for _ in range(max(1, count // 100)):
            width = int(torch.randint(9, (1,), generator=generator))
            start = int(torch.randint(max(1, count - width), (1,), generator=generator))
            times[row, :, start:start + width] = True
    return frames.masked_fill_(bands.to(frames.device), 0).masked_fill_(times.to(frames.device), 0)


# The CTC loss of a batch's phone log-probabilities (batch x frames x classes) - the clips' labels, concatenated, and
# their lengths
def ctc_loss(log_probs, counts, labels, label_lengths):
    return functional.ctc_loss(log_probs.transpose(0, 1).cpu(), labels, output_frames(counts).cpu(), label_lengths, zero_infinity=True)


# Edit distance between two sequences
def edit_distance(first, second):
    previous = list(range(len(second) + 1))
    for ix, item in enumerate(first, 1):
        current = [ix]
        for jx, other in enumerate(second, 1):
            current.append(min(previous[jx] + 1, current[jx - 1] + 1, previous[jx - 1] + (item != other)))
        previous = current
    return previous[-1]


# Greedy CTC decoding: each frame's best class, repeats collapsed, blanks dropped
def greedy(log_probs, count):
    best = log_probs[:count].argmax(dim=1).tolist()
    return [label for ix, label in enumerate(best) if label != 0 and (ix == 0 or label != best[ix - 1])]


# The phone error rate of a model on clips
def phone_error_rate(model, clips, bank, smooth, device):
    model.eval()
    errors = 0
    total = 0
    with torch.no_grad():
        for indexes in batches(clips, 400, 64, 0):
            audio, lengths = batch_audio(clips, indexes, device)
            frames, counts = log_mel(audio, lengths, bank, smooth)
            log_probs = model(frames, counts).cpu()
            for row, ix in enumerate(indexes):
                errors += edit_distance(greedy(log_probs[row], int(output_frames(counts[row]))), clips[ix]['labels'])
                total += len(clips[ix]['labels'])
    model.train()
    return errors / total


# The device's random generator state - the GPU's (MPS) has its own, which a resumed run restores; the CPU's is saved
# apart (torch.get_rng_state)
def device_rng_state(device):
    return torch.mps.get_rng_state() if device.type == 'mps' else None


def set_device_rng_state(device, state):
    if device.type == 'mps':
        torch.mps.set_rng_state(state)


# Main
def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m picohear_train.train')
    parser.add_argument('speech')
    parser.add_argument('test')
    parser.add_argument('run')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--channels', type=int, default=256)
    parser.add_argument('--dilations', default=','.join(map(str, DILATIONS)),
                        help="the blocks' dilations (comma-separated - one block each)")
    parser.add_argument('--rate', type=float, default=0.002)
    parser.add_argument('--dropout', type=float, default=0)
    parser.add_argument('--cepstra', type=int, default=0, help='keep this many cepstral coefficients (0: no smoothing)')
    parser.add_argument('--people', help="people's speech (tools/people.js's manifest) - its train split trained on, "
                        'its dev split choosing the best epoch')
    parser.add_argument('--synthetic', type=int, default=1, help='train on the synthetic speech (0: people only)')
    parser.add_argument('--resume', action='store_true', help="go on from the run's last epoch (its last.pt)")
    parser.add_argument('--init', help="start from a trained model's weights (a best.pt - its channels, too)")
    parser.add_argument('--bits', type=int, help='train the weights quantized to this many bits (export.py --bits)')
    parser.add_argument('--seed', type=int, default=1, help="the run's random seed (its initial weights, augmentation, and "
                        "batches' order)")
    parser.add_argument('--average', type=float, help="each step, average the weights at this decay (an exponential moving "
                        "average, 0.9995 say) - the average is measured and kept")
    parser.add_argument('--intermediate', type=float, default=0, help="the share of a second CTC loss on the middle block's "
                        'output (its output layer is the training\'s only - 0: none)')
    args = parser.parse_args(argv)
    os.makedirs(args.run, exist_ok=True)
    device = training_device()
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    # The clips
    started = time.time()
    train = (load_clips(args.speech, 'split', {'train'}) if args.synthetic else []) + \
        (load_clips(args.people, 'split', {'train'}) if args.people else [])
    sets = {
        'val': load_clips(args.speech, 'split', {'val'}),
        'val-voice': load_clips(args.speech, 'split', {'val-voice'}),
        'test-general': load_clips(args.test, 'set', {'general'}),
        'test-commands': load_clips(args.test, 'set', {'commands'}),
        'test-human': load_clips(args.test, 'set', {'human'}),
        'people-dev': load_clips(args.people, 'split', {'dev'}) if args.people else []
    }
    select = 'people-dev' if args.people else 'val-voice'
    hours = sum(len(clip['audio']) for clip in train) / 16000 / 3600
    print(f'{len(train)} training clips ({hours:.1f} h), loaded in {time.time() - started:.0f} s', flush=True)

    # The model and optimizer - AdamW, a linear warmup over the first epoch, then a cosine decay to 1%
    initial = torch.load(args.init, map_location='cpu') if args.init else None
    if initial is not None:
        args.channels = initial['channels']
        args.dilations = ','.join(map(str, initial.get('dilations', DILATIONS)))
    dilations = tuple(int(dilation) for dilation in args.dilations.split(','))
    model = Hearer(CLASSES, channels=args.channels, dilations=dilations, dropout=args.dropout).to(device)
    if initial is not None:
        model.load_state_dict(initial['model'])
    if args.bits:
        quantize_weights(model, args.bits)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f'{parameters:,} parameters', flush=True)

    # The weights' average (an exponential moving average - its buffers, the norms' statistics, too), measured and kept
    averaged = None
    if args.average:
        averaged = swa_utils.AveragedModel(model, multi_avg_fn=swa_utils.get_ema_multi_avg_fn(args.average), use_buffers=True)

    # The intermediate CTC loss: an output layer on the middle block's output, which a forward hook keeps - the training's
    # alone, not the model's
    intermediate = None
    kept = {}
    if args.intermediate:
        intermediate = nn.Conv1d(args.channels, CLASSES, 1).to(device)

        # (the hook's arguments are the block's)
        def keep(_block, _inputs, output):
            kept['middle'] = output

        model.blocks[(len(model.blocks) - 1) // 2].register_forward_hook(keep)
    trained = [*model.parameters(), *(intermediate.parameters() if intermediate is not None else [])]
    optimizer = torch.optim.AdamW(trained, lr=args.rate, weight_decay=0.01)
    steps_per_epoch = len(batches(train, 300, 96, 0))
    total_steps = args.epochs * steps_per_epoch

    # The learning rate's share at a step
    def schedule(step):
        return min(1, (step + 1) / steps_per_epoch) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, step / total_steps))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    banks = warp_banks(device)
    bank = filterbank().to(device)
    smooth = smoothing(args.cepstra).to(device) if args.cepstra else None

    # The epochs - resumed from the last one's state (its model, optimizer, schedule, best, and random generators)
    best = None
    first = 1
    log_path = os.path.join(args.run, 'log.jsonl')
    last_path = os.path.join(args.run, 'last.pt')
    if args.resume:
        last = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        scheduler.load_state_dict(last['scheduler'])
        generator.set_state(last['generator'])
        torch.set_rng_state(last['cpu_rng'])
        set_device_rng_state(device, last['mps_rng'])
        best = last['best']
        if averaged is not None:
            averaged.load_state_dict(last['average'])
        if intermediate is not None:
            intermediate.load_state_dict(last['intermediate'])
        first = last['epoch'] + 1
        print(f'resumed after epoch {last["epoch"]}', flush=True)
    elif os.path.exists(log_path):
        raise FileExistsError(f'{log_path} exists - a new run needs a new directory (or --resume)')
    for epoch in range(first, args.epochs + 1):
        started = time.time()
        losses = []
        for indexes in batches(train, 300, 96, (args.seed - 1) * 1000 + epoch):
            audio, lengths = batch_audio(train, indexes, device)
            audio, lengths, item_banks = augment(audio, lengths, banks, generator)
            frames, counts = log_mel(audio, lengths, item_banks, smooth)
            frames = spec_augment(frames, counts, generator)
            log_probs = model(frames, counts)
            labels = torch.tensor([label for ix in indexes for label in train[ix]['labels']], dtype=torch.long)
            label_lengths = torch.tensor([len(train[ix]['labels']) for ix in indexes], dtype=torch.long)
            loss = ctc_loss(log_probs, counts, labels, label_lengths)
            if intermediate is not None:
                middle = torch.log_softmax(intermediate(kept['middle']), dim=1).transpose(1, 2)
                loss = (1 - args.intermediate) * loss + args.intermediate * ctc_loss(middle, counts, labels, label_lengths)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if averaged is not None:
                averaged.update_parameters(model)
            losses.append(loss.item())
        measured = averaged.module if averaged is not None else model
        rates = {name: phone_error_rate(measured, clips, bank, smooth, device) for name, clips in sets.items() if clips}
        entry = {'epoch': epoch, 'loss': sum(losses) / len(losses), **rates, 'seconds': time.time() - started}
        if averaged is not None:
            entry['unaveraged'] = phone_error_rate(model, sets[select], bank, smooth, device)
        with open(log_path, 'a', encoding='utf-8') as file:
            file.write(json.dumps(entry) + '\n')
        unaveraged = f', {select} unaveraged {entry["unaveraged"]:.1%}' if averaged is not None else ''
        print(f'epoch {epoch}: loss {entry["loss"]:.3f}, PER ' + ', '.join(f'{name} {rate:.1%}' for name, rate in rates.items()) +
              f'{unaveraged} ({entry["seconds"]:.0f} s)', flush=True)
        if best is None or rates[select] < best:
            best = rates[select]
            torch.save({
                'model': plain_state(measured), 'channels': args.channels, 'dilations': dilations, 'cepstra': args.cepstra,
                'epoch': epoch
            }, os.path.join(args.run, 'best.pt'))
        torch.save({
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'epoch': epoch,
            'best': best, 'generator': generator.get_state(), 'cpu_rng': torch.get_rng_state(),
            'mps_rng': device_rng_state(device), 'average': averaged.state_dict() if averaged is not None else None,
            'intermediate': intermediate.state_dict() if intermediate is not None else None
        }, f'{last_path}.tmp')
        os.replace(f'{last_path}.tmp', last_path)


if __name__ == '__main__':
    main()
