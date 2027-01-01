# PicoHear

[![npm](https://img.shields.io/npm/v/picohear)](https://www.npmjs.com/package/picohear)
[![GitHub](https://img.shields.io/github/license/craigahobbs/picohear)](https://github.com/craigahobbs/picohear/blob/main/LICENSE)
[![Responsible Maintenance](https://craigahobbs.github.io/responsible-maintenance/badge.svg)](https://craigahobbs.github.io/responsible-maintenance/)

PicoHear is English speech recognition in pure JavaScript, its model about two megabytes (1.9 MB compressed): a small
network hears phones, and a word list, a language model, and a decoder turn them into text - numbers as digits
("transfer 100 dollars"). No dependencies, no server, no WebAssembly. It's meant for a site you talk to: its commands,
expected phrases it favors, recognized well (95% of a banking site's commands, said by eight synthetic voices it never
heard, matched with [voice-commands](https://github.com/craigahobbs/voice-commands)); and general speech roughly (13%
word error on LibriSpeech test-clean, people reading books, and 19% on everyday sentences people wrote, said by synthetic
voices - a large recognizer's is a few percent).

Part of the PicoVox family: [PicoVox](https://github.com/craigahobbs/picovox) speaks, PicoHear hears.


## Installation

```sh
npm install picohear
```


## Usage

```javascript
import {PicoHear} from 'picohear';

// The model is built in - loading it takes about a tenth of a second
const hear = new PicoHear();

// Optionally, favor the phrases you expect - a site's commands, say
hear.expect(['go back', 'show page two', 'open the menu']);

// An utterance's samples (a Float32Array, -1 to 1) to text - a microphone's 48 kHz, say
const text = hear.transcribe(audio, {'sampleRate': 48000});
```

A whole utterance at a time - after a voice detector hears its end
([voice-commands](https://github.com/craigahobbs/voice-commands) is a page's side of it: the microphone, the voice
detector, the worker, and the commands). It's an ES module that imports only its own files - in Node, a worker, or a
page (bundled, or `picohear` in the page's import map):

- **Its text.** The words are lowercase, numbers are digits ("show page 2"), and filler sounds are themselves ("um",
  "hmm").
- **Any sample rate.** The network hears 16 kHz (`SAMPLE_RATE`) - `transcribe` resamples other rates (8 to 192 kHz).
  `Resampler` resamples audio as it comes, a block at a time.
- **A lead-in.** Keep the sound before the speech, as a voice detector does - about 0.3 seconds. Audio that starts at
  the speech's first sample is heard as well (the banking site's commands found: 95% with it, and 95% without) -
  audio that starts after it has lost what was said.
- **Expected phrases.** Each is its spoken-form words ("show page two", not "show page 2"), each in the word list - a
  word that isn't has its phones: `{'text': 'open zorbify', 'phones': 'OW P AH N | Z AO R B IH F AY'}` (ARPAbet without
  stress digits - `PHONES` - as PicoVox's pronunciations give them, " | " between words). `phraseModel` makes their
  model ahead (a site's build, say) - of phrases each with its phones, as it has no word list - and `expect` takes it,
  too: how often each word follows another, and two others (`phraseTriples` makes those from a site's own counts -
  voice-commands' compiler weighs each command the same). `expect([])` expects nothing.
- **General speech.** `transcribe(audio, {'expected': false})` doesn't favor the expected phrases (a message, dictated).
  Hearing the same audio again - as general speech, after its phrases - reuses the network's work. Its 40,000 words
  are books' and today's ("email", "website", "app") - a name or a rare word may not be among them, and is heard as
  words that are. A word the expected phrases add is heard only with them.
- **In a worker.** `transcribe` takes about 4% of the utterance's length (Node, an Apple M3 Max: 70 ms for two
  seconds - 110 ms the first time), and longer on a phone - run it in a Web Worker so the page doesn't pause. It needs
  nothing of the page.
- **Its cost.** The package is 3.1 MB of JavaScript - the model's 2.2 MB as base64 (2.0 MB with gzip, 1.9 MB with
  brotli). Loading takes about a tenth of a second and 70 MB of memory; each `expect` about 60 ms, and its phrases
  40 MB more (a second decoder).

Audio that isn't a `Float32Array`, has a sample that isn't a number, or has a sample rate out of range, and a phrase
that isn't its words (or its words and their phones), has a word not in the word list and no phones, or has phones
that aren't `PHONES`, throw an error - a failed `expect` keeps the phrases before.


## How It Works

[DESIGN.md](https://github.com/craigahobbs/picohear/blob/main/DESIGN.md) is the design: the front end (`lib/features.js`), the network (`lib/model.js`), the
words and language model (`lib/words.js`), the decoder (`lib/decoder.js`), and the written form (`lib/numbers.js`).
[lib/models/README.md](https://github.com/craigahobbs/picohear/blob/main/lib/models/README.md) describes the model and its training, and [PLAN.md](https://github.com/craigahobbs/picohear/blob/main/PLAN.md) the
measurements.


## The Model's Data

The code is MIT-licensed. The network was trained on [LibriSpeech](https://github.com/craigahobbs/picohear/blob/main/lib/models/README.md) (CC BY 4.0 - its authors and
license are in the model card) and on generated speech; the word list and language model are from public-domain
books, a local language model's everyday sentences (Apache 2.0), and people's (Tatoeba's and Common Voice's, CC0).


## Development

PicoHear is developed using [javascript-build](https://github.com/craigahobbs/javascript-build#readme); its training
(`train/`, the Python package `picohear_train`) is developed using
[python-build](https://github.com/craigahobbs/python-build#readme):

```sh
make commit                         # tests, lint, docs, 100% coverage - and the training package's gate
```

The model's data, training, and export (macOS - `afconvert`, and `say` for the test sets; PyTorch on Apple silicon;
`make everyday` writes with Qwen 4 through Ollama, in about seven hours; `make speech` speaks with Phonon through
Ollama, and downloads Kokoro's model and ONNX Runtime for it; the commands'
test sets and measurements use [voice-commands](https://github.com/craigahobbs/voice-commands), beside this
repository - `../voice-commands`):

```sh
make everyday                       # the everyday sentences: runs/everyday-text/ (no target removes them)
make corpus speech people testset   # the data: downloads/data/ (make clean keeps it; make superclean removes it)
make train tune quantize export     # the network: lib/models/networkModel.js (its runs: runs/ - no target removes them)
make words                          # the words and language model: lib/models/wordModel.js (build/model/words.bin)
```
