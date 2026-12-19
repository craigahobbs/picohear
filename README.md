# PicoHear

[![Responsible Maintenance](https://craigahobbs.github.io/responsible-maintenance/badge.svg)](https://craigahobbs.github.io/responsible-maintenance/)

PicoHear is speech recognition in pure JavaScript, its model about two megabytes (1.4 MB compressed): a small network
hears phones, and a word list, a language model, and a decoder turn them into text - numbers as digits ("transfer 100
dollars"). No dependencies, no server, no WebAssembly. It's meant for a site you talk to: its commands, expected
phrases it favors, recognized well (88% of a banking site's commands, from voices it never heard); and general speech
roughly (19% word error on LibriSpeech test-clean - a large recognizer's is a few percent).

Part of the PicoVox family: [PicoVox](https://github.com/craigahobbs/picovox) speaks, PicoHear hears.


## Usage

```javascript
import {PicoHear, phraseModel} from 'picohear';

// The model's two files (model/), as bytes
const hearer = new PicoHear(modelBytes, wordsBytes);

// Optionally, favor a site's phrases - their model (phraseModel makes it from each phrase's spoken-form words and
// their phones, as a site is built: each word's phones, and how often each word follows another)
hearer.expect(phraseModel([{'text': 'transfer fifty dollars', 'phones': 'T R AE N S F ER | F IH F T IY | D AA L ER Z'}]));

// An utterance's 16 kHz samples (a Float32Array, -1 to 1) to text
const text = hearer.transcribe(audio);
```

A whole utterance at a time - after a voice detector hears its end. Recognition takes about 5% of the utterance's
length (Node, an Apple M3).


## How it works

[DESIGN.md](DESIGN.md) is the design: the front end (`lib/features.js`), the network (`lib/model.js`), the words and
language model (`lib/words.js`), the decoder (`lib/decoder.js`), and the written form (`lib/numbers.js`).
[model/README.md](model/README.md) describes the model and its training, and [PLAN.md](PLAN.md) the measurements.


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
