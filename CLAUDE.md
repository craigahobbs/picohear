# CLAUDE.md

Notes for coding agents working in this repository.

## Project overview

PicoHear (the npm package `picohear`, to be) - speech recognition in pure JavaScript, about two megabytes: a small
network hears phones, and words, a language model, and a decoder turn them into text. Part of the PicoVox family
(PicoVox speaks, PicoOCR reads, PicoHear hears). [DESIGN.md](DESIGN.md) is the design; [PLAN.md](PLAN.md) is the
working plan - read it before starting work, and keep it current (a result, a start or a stop, or a decision is written
there when it happens).

The project is in its pilot: the training first (`train/`), the package (`lib/`) once the pilot shows the approach works.

- `tools/` - Node tools that make the data, with PicoVox's front end and G2P (the labels' one definition):
  `corpus.js` (the books' sentences and their phones), `speech.js` (the training speech - Phonon through Ollama, and
  PicoVox), `testset.js` (the test sets - macOS voices, never trained on)
- `train/` - the training, the Python package `picohear_train` (`train/src/picohear_train/__init__.py` documents each
  module), run in `build/venv-train` (`make build/venv-train.build` - PyTorch and numpy); its data in `train/data/`
- `build/` - gitignored: the environment, the data (`build/data/`), and the runs
- `downloads/` - gitignored: the pinned books

## The pipeline

`make corpus speech people testset` (the data), `make train` (`build/train/run` - log.jsonl and best.pt).

## Conventions

- Code style: 4-space indent, single-quoted strings and object keys, a short comment above each function and block,
  descriptive names, lines at most 140 characters
- Training on people's speech (LibriSpeech train-clean-100) and generated speech (Phonon, PicoVox, macOS voices);
  measuring only on people and voices the training never hears - the test sets choose nothing (the best epoch and the
  decoder's settings are chosen by people-dev, LibriSpeech's dev-clean)
- Stop a process by its PID (never `pkill -f` with a pattern)
- Never touch the user's other files or editor sessions
