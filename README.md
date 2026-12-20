# PicoHear

[![Responsible Maintenance](https://craigahobbs.github.io/responsible-maintenance/badge.svg)](https://craigahobbs.github.io/responsible-maintenance/)

PicoHear is speech recognition in pure JavaScript, its model about two megabytes (1.4 MB compressed): a small network
hears phones, and a word list, a language model, and a decoder turn them into text - numbers as digits ("transfer 100
dollars"). No dependencies, no server, no WebAssembly. It's meant for a site you talk to: its commands, expected
phrases it favors, recognized well (88% of a banking site's commands, said by eight synthetic voices it never heard,
matched with [voice-commands](https://github.com/craigahobbs/voice-commands)); and general speech roughly (19% word
error on LibriSpeech test-clean - a large recognizer's is a few percent).

Part of the PicoVox family: [PicoVox](https://github.com/craigahobbs/picovox) speaks, PicoHear hears.


## Installation

```sh
npm install picohear
```


## Usage

```javascript
import {PicoHear, phraseModel} from 'picohear';

// The model's two files (the package's model/), as bytes - in a browser, fetched (a Uint8Array or an ArrayBuffer)
const modelUrl = new URL('../model/', import.meta.resolve('picohear'));
const [modelBytes, wordsBytes] = await Promise.all(['picohear.safetensors', 'words.bin'].map(
    async (name) => (await fetch(new URL(name, modelUrl))).arrayBuffer()
));
const hearer = new PicoHear(modelBytes, wordsBytes);

// Optionally, favor a site's phrases - their model (phraseModel makes it from each phrase's spoken-form words and
// their phones, as a site is built: each word's phones, and how often each word follows another)
hearer.expect(phraseModel([{'text': 'transfer fifty dollars', 'phones': 'T R AE N S F ER | F IH F T IY | D AA L ER Z'}]));

// An utterance's 16 kHz samples (a Float32Array, -1 to 1) to text
const text = hearer.transcribe(audio);
```

In Node, read the files instead:

```javascript
import {readFileSync} from 'node:fs';

const model = new URL('../model/', import.meta.resolve('picohear'));
const hearer = new PicoHear(readFileSync(new URL('picohear.safetensors', model)), readFileSync(new URL('words.bin', model)));
```

A whole utterance at a time - after a voice detector hears its end:

- **16 kHz.** The samples must be 16 kHz - a browser's microphone is usually 48 kHz, so resample it. Other rates
  aren't detected - they're heard wrong.
- **In a worker.** `transcribe` takes about 6% of the utterance's length (Node, an Apple M3 Max: 120 ms for two
  seconds), and longer on a phone - run it in a Web Worker so the page doesn't pause. It needs nothing of the page.
- **Its cost.** Loading takes about 0.1 second and 55 MB of memory, and each `expect` about 50 ms.
- **Its words.** The text is the word list's words and the phrases' (lowercase), numbers as digits, and filler sounds
  ("um", "hmm") as themselves.
- **Phones.** A phrase's phones are ARPAbet without stress digits (`PHONES`), " | " between words - as PicoVox's
  pronunciations give them.

A truncated or wrong model or word file, audio that isn't a `Float32Array` or has a sample that isn't a number, or a
phrase whose phones aren't `PHONES` throws an error.


## How it works

[DESIGN.md](https://github.com/craigahobbs/picohear/blob/main/DESIGN.md) is the design: the front end (`lib/features.js`), the network (`lib/model.js`), the
words and language model (`lib/words.js`), the decoder (`lib/decoder.js`), and the written form (`lib/numbers.js`).
[model/README.md](https://github.com/craigahobbs/picohear/blob/main/model/README.md) describes the model and its training, and [PLAN.md](https://github.com/craigahobbs/picohear/blob/main/PLAN.md) the
measurements.


## The model's data

The code is MIT-licensed. The network was trained on [LibriSpeech](https://github.com/craigahobbs/picohear/blob/main/model/README.md) (CC BY 4.0 - its authors and
license are in the model card) and on generated speech; the word list and language model are from public-domain
books.


## Development

PicoHear is developed using [javascript-build](https://github.com/craigahobbs/javascript-build#readme); its training
(`train/`, the Python package `picohear_train`) is developed using
[python-build](https://github.com/craigahobbs/python-build#readme):

```sh
make commit                         # tests, lint, docs, 100% coverage - and the training package's gate
```

The model's data, training, and export (macOS - `say` and `afconvert`; PyTorch on Apple silicon):

```sh
make corpus speech people testset   # the data: downloads/data/ (make clean keeps it; make superclean removes it)
make train quantize export          # the network: model/picohear.safetensors
make words                          # the words and language model: model/words.bin
```
