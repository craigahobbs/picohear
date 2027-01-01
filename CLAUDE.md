# CLAUDE.md

Notes for coding agents working in this repository.

## Project Overview

PicoHear (the npm package `picohear`, to be) - English speech recognition in pure JavaScript, about two megabytes: a
small network hears phones, and words, a language model, and a decoder turn them into text. Part of the PicoVox family
(PicoVox speaks, PicoOCR reads, PicoHear hears). [DESIGN.md](DESIGN.md) is the design; [PLAN.md](PLAN.md) is the working
plan - read it before starting work, and keep it current (a result, a start or a stop, or a decision is written there
when it happens).

- `lib/` - the package: `index.js` (`PicoHear`), `resample.js`, `features.js`, `model.js`, `words.js`, `decoder.js`,
  `numbers.js` - tested in `test/` (`make commit` - 100% coverage)
- `lib/models/` - the package's model, as the modules it imports (generated - `tools/modelModule.js`): `networkModel.js`
  (the network, `picohear.safetensors`) and `wordModel.js` (the words and language model, `words.bin`), each file's
  bytes as base64; and its card (`lib/models/README.md`). The files themselves are in `build/model/` (`make export`,
  `make words`); the measuring tools take either.

- `tools/` - Node tools that make the data, with PicoVox's front end and G2P (the labels' one definition):
  `corpus.js` (the books' sentences and their phones), `everyday.js` (today's sentences - a local model's, through
  Ollama, and people's, CC0), `speech.js` (the training speech - its voice sources in
  `voices/`: Phonon through Ollama, PicoVox, and Kokoro through ONNX Runtime), `people.js` (LibriSpeech - with
  `librispeech.js`), `testset.js` (the test sets), `words.js` (the word file - with `fillers.js`), `modelModule.js` (a
  model file as its module), and the measurements - `hear.js` (the package's outputs for a set - `--lead-in` for the
  commands, as a page hears them), `wer.js`, `commands.js` (with `site.js` - voice-commands' bank site, compiled by its
  compiler: the commands and the site's phrase model), and `parity.js` (the package against PyTorch, on a clip).
  Tested in `test/tools/`: a tool's `main` takes its arguments, and what a test can't run (LibriSpeech and `say`, the
  voice sources, `../voice-commands`); each command line is tested too, in a process of its own (`test/helpers.js`'s
  `runTool`). The tests need no network, no data, and no voice engine but PicoVox
- `train/` - the training, the python-build package `picohear_train` (`train/src/picohear_train/__init__.py` documents
  each module; its unit tests in `train/src/tests/`), run in `build/venv-train` (`make build/venv-train.build` - PyTorch
  and numpy); its data in `train/data/`
- `build/` - gitignored: the environment and the outputs (`make clean` removes it)
- `downloads/` - gitignored: the pinned books, LibriSpeech (its audio, and its language model text), and the data
  (`downloads/data/` - `DATA_DIR`) - hours of speech, so `make clean` keeps them (`make superclean` removes them)
- `runs/` - gitignored: the training's runs (`TRAIN_DIR`), the everyday sentences (`runs/everyday-text/` -
  `EVERYDAY_DIR`), and the scratch scripts and results that go with them - hours of work that can't be made again bit for
  bit, so no make target removes them. Never put a checkpoint anywhere else

## javascript-build

This is a [javascript-build](https://github.com/craigahobbs/javascript-build#readme) package. Read the javascript-build
skill before running tests, lint, or coverage, changing the Makefile, adding or upgrading a dependency, optimizing or
simplifying code, or preparing a release:
[`../javascript-build/SKILL.md`](../javascript-build/SKILL.md) if that file exists, otherwise
[https://raw.githubusercontent.com/craigahobbs/javascript-build/main/SKILL.md](https://raw.githubusercontent.com/craigahobbs/javascript-build/main/SKILL.md).

`make commit` is the gate - the tests, lint, the documentation, and 100% coverage (`lib/`, `test/`, and `tools/`) - and
the training package's (`make -C train commit`).

## python-build (train/)

`train/` is a [python-build](https://github.com/craigahobbs/python-build#readme) package (its unit tests in
`train/src/tests/`): unittest with `-W error`, pylint, and 100% branch coverage. Its tests run on the CPU, fast, with
no data: tiny clips and manifests, and a tiny network (`tests/helpers.py`). Its dependencies (`pyproject.toml`) are
pinned as `train/requirements.txt` pins the training's (a unit test checks they match). The training's modules each have
a `main(argv)` and choose their device with `training_device()` (MPS or the CPU) - the tests run them on the CPU.

Read the python-build skill before running its tests, lint, or coverage, changing `train/Makefile`, adding or upgrading
a dependency, optimizing or simplifying code, or preparing a release:
[`../python-build/SKILL.md`](../python-build/SKILL.md) if that file exists, otherwise
[https://raw.githubusercontent.com/craigahobbs/python-build/main/SKILL.md](https://raw.githubusercontent.com/craigahobbs/python-build/main/SKILL.md).

## Responsible Maintenance

This project follows [Responsible Maintenance](https://craigahobbs.github.io/responsible-maintenance/): 100% unit test
coverage, minimal total dependencies, pedantic static analysis, and no unused code. The javascript-build and
python-build skills say how each is carried out here. After a meaningful code change, run their profile-guided
optimization loop and then their simplification loop.

## The Pipeline

`make corpus everyday speech people testset` (the data - `everyday` takes hours, and resumes where it stopped),
`make train` (`runs/run` - log.jsonl, best.pt, and last.pt for `--resume`), `make tune` (that network, tuned on the
everyday clips it hadn't heard, `runs/everyday`), `make quantize` (the 4-bit fine-tuning, `runs/everyday-quantized`),
`make export` and `make words` (the package's model, `lib/models/`).

## Conventions

- Code style: 4-space indent, single-quoted strings and object keys, a short comment above each function and block,
  descriptive names, lines at most 140 characters
- Training only on speech whose license lets the model be MIT: people's (LibriSpeech train-clean-100, CC BY 4.0) and
  generated (the voice sources, tools/voices/: Phonon and Kokoro - Apache 2.0 - and PicoVox); never macOS's voices
  (personal, non-commercial use), which only measure;
  measuring only on people and voices the training never hears - the test sets choose nothing (the best epoch and the
  decoder's settings are chosen by people-dev, LibriSpeech's dev-clean, and the text and its share by everyday-dev and
  contributed-dev, too)
- The word file's text: public-domain books, a local licensed model's sentences (never a cloud model's), and people's
  (CC0); a test set's sentence is never in it (`tools/everyday.js` removes them)
- Stop a process by its PID (never `pkill -f` with a pattern)
- Never touch the user's other files or editor sessions
