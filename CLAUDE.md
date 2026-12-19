# CLAUDE.md

Notes for coding agents working in this repository.

## Project overview

PicoHear (the npm package `picohear`, to be) - speech recognition in pure JavaScript, about two megabytes: a small
network hears phones, and words, a language model, and a decoder turn them into text. Part of the PicoVox family
(PicoVox speaks, PicoOCR reads, PicoHear hears). [DESIGN.md](DESIGN.md) is the design; [PLAN.md](PLAN.md) is the
working plan - read it before starting work, and keep it current (a result, a start or a stop, or a decision is written
there when it happens).

- `lib/` - the package: `index.js` (`PicoHear`), `features.js`, `model.js`, `words.js`, `decoder.js`, `numbers.js` -
  tested in `test/` (`make commit` - 100% coverage)
- `model/` - the package's model: `picohear.safetensors` (the network) and `words.bin` (the words and language model),
  and its card (`model/README.md`)

- `tools/` - Node tools that make the data, with PicoVox's front end and G2P (the labels' one definition):
  `corpus.js` (the books' sentences and their phones), `speech.js` (the training speech - Phonon through Ollama, PicoVox,
  macOS voices), `people.js` (LibriSpeech), `testset.js` (the test sets), `words.js` (the word file), and the
  measurements - `hear.js` (the package's outputs for a set), `wer.js`, `commands.js` (with `site.js` -
  voice-commands' bank site, compiled by its compiler: the commands and the site's phrase model)
- `train/` - the training, the Python package `picohear_train` (`train/src/picohear_train/__init__.py` documents each
  module), run in `build/venv-train` (`make build/venv-train.build` - PyTorch and numpy); its data in `train/data/`
- `build/` - gitignored: the environment, the runs, and the outputs (`make clean` removes it)
- `downloads/` - gitignored: the pinned books, LibriSpeech (its audio, and its language model text), and the data
  (`downloads/data/` - `DATA_DIR`; hours of speech, so `make clean` keeps it - `make superclean` removes it)

## javascript-build

This is a [javascript-build](https://github.com/craigahobbs/javascript-build#readme) package. Read the javascript-build
skill before running tests, lint, or coverage, changing the Makefile, adding or upgrading a dependency, optimizing or
simplifying code, or preparing a release:
[`../javascript-build/SKILL.md`](../javascript-build/SKILL.md) if that file exists, otherwise
[https://raw.githubusercontent.com/craigahobbs/javascript-build/main/SKILL.md](https://raw.githubusercontent.com/craigahobbs/javascript-build/main/SKILL.md).

`make commit` is the gate - the tests, lint (`lib/`, `test/`, and `tools/`), the documentation, and 100% coverage of
`lib/` and `test/`.

## The pipeline

`make corpus speech people testset` (the data), `make train` (`build/train/run` - log.jsonl, best.pt, and last.pt for
`--resume`), `make quantize` (the 4-bit fine-tuning, `build/train/quantized`), `make export` and `make words` (the
package's model, `model/`).

## Conventions

- Code style: 4-space indent, single-quoted strings and object keys, a short comment above each function and block,
  descriptive names, lines at most 140 characters
- Training on people's speech (LibriSpeech train-clean-100) and generated speech (Phonon, PicoVox, macOS voices);
  measuring only on people and voices the training never hears - the test sets choose nothing (the best epoch and the
  decoder's settings are chosen by people-dev, LibriSpeech's dev-clean)
- Stop a process by its PID (never `pkill -f` with a pattern)
- Never touch the user's other files or editor sessions
