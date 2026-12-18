# PicoHear design

PicoHear is speech recognition - speech to text - in pure JavaScript, in about two megabytes. This is its design: the
idea, the parts, the training, and the measurements that check them. [PLAN.md](PLAN.md) is where the work stands.


## The idea

A large speech recognizer's weights learn three things: invariances by brute force (every speaker, microphone, and room
it has heard, each stored), language (Moonshine's decoder is a language model, its 32K-token tables alone 10M
parameters of spelling), and the slack that makes a large network easy to train. Very little of it is "which sound is
this?"

PicoVox showed the way back: put what is known in code, and let a small network learn only the rest - 281K parameters
speaking interpretable synthesizer parameters, matching a 43M-parameter TTS model. PicoHear is its inverse:

~~~
PicoVox:   phones  ->  network  ->  vocal tract and voice  ->  synthesizer  ->  sound
PicoHear:  sound  ->  front end (speaker, pitch, and room removed)  ->  network  ->  phones  ->  words  ->  sentences
~~~

The network hears phones only. Everything known lives in code and plain data:

| Variation | What it does | Where it's handled |
| --- | --- | --- |
| Microphone and room coloring | A fixed filter - a constant in the log spectrum | The front end: each band's mean removed |
| Loudness | A gain | The same - log-mel minus its mean |
| Vocal tract length | Scales the formants - a shift on a log-frequency axis | Training variation now; a frequency convolution later |
| Pitch | Harmonics over the spectral envelope | The mel bands' smoothing now; the cepstrum's later |
| Speaking rate | Time stretching | CTC's alignment |
| Spelling | English orthography | A word list with PicoVox's pronunciations (PicoVox's G2P) |
| Language | Which words follow which | A word language model (counts) |
| A site's commands | The phrases it expects | The decoder, biased toward them |


## The parts

1. **The front end** (code) - 16 kHz audio to log-mel frames: 25 ms windows every 10 ms, 80 bands from 60 to 7600 Hz,
   each band's mean removed.
2. **The network** (weights) - log-mel frames to the 39 ARPAbet phones (and CTC's blank) every 20 ms.
3. **The words** (data) - a word list and each word's phones, from PicoVox's G2P - the one definition of how a word
   sounds, shared with the training labels.
4. **The language model** (data) - word counts.
5. **The decoder** (code) - a beam search for the words whose phones best fit the network's, weighted by the language
   model.


## The training

Every training sample is generated - as PicoOCR renders its lines, PicoHear speaks its sentences:

- **Texts** - the pinned Project Gutenberg books (train/data/books.json, PicoVox's pins), each sentence's words and
  phones as PicoVox's front end says them (tools/corpus.js)
- **Voices** - Phonon (a local TTS model through Ollama): its 25 standard British and American voices and 12
  characters; and PicoVox: its 12 voices in its 11 styles, at rates of 0.8 to 1.3 (tools/speech.js)
- **Variation**, generated on the GPU (train/src/picohear_train/augment.py) - speed 0.85 to 1.15, vocal tract length
  (the mel bands scaled 0.88 to 1.12), reverb (half: RT60 0.1 to 0.7 s), and noise (half: white or pink, 5 to 40 dB
  SNR); and SpecAugment's masks
- **Labels** - the sentence's phones; CTC needs no alignment

### The measurements

Voices the training never hears, all of them:

- **val-voice** - two of Phonon's voices held out (Bryony and Teddy) - chooses the best epoch
- **test-general** - held-out sentences spoken by eight macOS voices - another TTS family (tools/testset.js)
- **test-commands** - voice-commands' bank dev phrases, the same eight voices
- **Real speech** - human recordings (to come)

The phone error rate (greedy decoding) first; then, with the words and language model, the word error rate; then the
commands found in the text.
