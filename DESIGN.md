# PicoHear Design

PicoHear is English speech recognition - speech to text - in pure JavaScript, in about two megabytes. This is its
design: the idea, the parts, the training, and the measurements that check them. [PLAN.md](PLAN.md) is where the work
stands.


## The Idea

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

The network hears phones only. Everything known lives in code and plain data. One thing can't be: the variety of
people's voices. PicoVox can be small because it chooses its output - one good voice; a recognizer can't choose its
input, and the network learns only the variety it hears. Synthetic voices are islands (training on one synthesizer
teaches that synthesizer - PLAN.md's runs A to M), so the network hears people:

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


## The Parts

1. **The front end** (code) - 16 kHz audio to log-mel frames: 32 ms windows every 10 ms (the first at the first
   sample, no padding), 80 bands from 60 to 7600 Hz, each band's mean over the utterance removed. A whole utterance at
   a time - the voice detector's, after its speech ends. The package hears 0.1 s of silence before it: without a moment
   of quiet first, the network loses the first phone.
2. **The network** (weights) - log-mel frames to the 39 ARPAbet phones (and CTC's blank) every 20 ms: a strided
   convolution, then residual blocks - a dilated depthwise convolution (kernels of 9), a pointwise one, SiLU, and
   squeeze-and-excitation (each channel scaled by what the utterance's average says: whose voice, which room). Exported
   (`export.py`) with batch norm folded into the convolutions, as a safetensors file - float32, or quantized: each group
   of 32 weights is a float16 scale and a small signed integer per weight (`--bits`, packed), dequantized on load
   (`lib/model.js`). The depthwise kernels, 2% of the weights, stay float16: at 4 bits they cost as much as the
   pointwise ones, 80% of them. The network (384 channels, 11 blocks) is 8.2 MB as float32, 1.25 MB at 4 bits.
3. **The words** (data) - a word list and each word's phones, from PicoVox's G2P - the one definition of how a word
   sounds, shared with the training labels.
4. **The language model** (data) - an interpolated Kneser-Ney word bigram. The words and the language model are one
   file (`lib/words.js`): varint word indexes and one-byte log-probabilities (tenths of a nat - no measurable cost),
   1.0 MB (0.5 MB with brotli) for 40K words and 120K pairs, the pairs that most change the model kept. Its text is two
   sources, each with its own counts: 20 million words of books (the training's, and LibriSpeech's language model text),
   and, 35% of the model, 2.25 million words of everyday sentences (`tools/everyday.js`) - what people say today, which
   the books lack ("email", "website", "app"): a local language model's, and people's (CC0).
5. **The decoder** (code) - a beam search for the words whose phones best fit the network's, weighted by the language
   model, and optionally favoring a site's expected phrases (its commands): their model (`phraseModel` - each word's
   phones, how often each word follows another, and the next words after two words where the two narrow them - "the"
   after "take" is followed by what can be taken), made when the site is built, is mixed into the language model. Of
   the hypotheses with the same future at the same phone of the next word, only the best goes on - the same last word
   (the language model sees one word back) and the same expected words after the last two (the phrases' two words
   that share their next words share one distribution) - so the beam holds different futures. A blank costs a little
   (the network says "no new phone" too readily). Its text is spoken-form words - lowercase, numbers as words, as
   they're heard.
6. **The written form** (code, `lib/numbers.js`) - the spoken numbers as digits: "transfer one hundred dollars" is
   "transfer 100 dollars", "two point five" is "2.5". It inverts PicoVox's `numberWords` - its tests turn every number
   PicoVox says, to a million, back into its digits. A lone "one" stays a word ("which one", "no one") unless a unit
   follows it or another number is beside it.


## The Training

Two kinds of speech:

- **People** - LibriSpeech's train-clean-100 (251 people reading, 100 hours - CC BY 4.0, https://www.openslr.org/12),
  labeled as the generated speech is (tools/people.js): the variety of people's voices, which only people have
- **Generated speech** - what people's recordings lack: short utterances (commands), and any word or phrase a site needs

The generated speech:

- **Texts** - the pinned Project Gutenberg books (train/data/books.json, PicoVox's pins), each sentence's words and
  phones as PicoVox's front end says them (tools/corpus.js); and the everyday sentences (tools/everyday.js - Qwen 4 35B's,
  through Ollama, pinned by its checkpoint's digest - Apache 2.0; Tatoeba's CC0 sentences; and those Common Voice's
  volunteers contributed, CC0), 200 of them a voice
- **Voices** - the voice sources (tools/voices/, tools/speech.js): Phonon (a local TTS model through Ollama, pinned by
  its checkpoint's digest - Apache 2.0, its model and voices): its 25 standard British and American voices and 12
  characters; PicoVox (MIT): its 12 voices in its 11 styles, at rates of 0.8 to 1.3; and Kokoro (Kokoro-82M - Apache
  2.0, its model and voices, downloaded at a pinned revision when it speaks; ONNX Runtime, MIT, installed for it in
  build/speech/): its 28 American and British voices, speaking the corpus's phones with their stress (so a clip's phones
  are what was said), at rates of 0.9 to 1.15. A source is a module - adding or swapping one (better voices) is a module
  and a line in tools/speech.js. Not macOS's voices - their license is for personal, non-commercial use; they only
  measure
- **Short utterances** - fragments of one to four words of the training sentences, as commands are short; the filler
  sounds, alone and before a fragment; and the short replies people say alone ("yes", "okay")
- **Short averages** - half the training's utterances have their averages (the bands' means, and squeeze-and-excitation's)
  taken over a short stretch (0.3 to 2 s): a command's average says less about its voice than a sentence's
- **Variation**, generated on the GPU (train/src/picohear_train/augment.py) - speed 0.85 to 1.15; silence before and
  after (0 to 0.6 s); another talker underneath (a fifth, 10 to 30 dB down); reverb (half: RT60 0.1 to 0.7 s,
  direct-to-reverberant ratio -3 to 15 dB); noise (white, pink, or brown - half at 5 to 40 dB SNR, the rest a
  microphone's floor); a microphone's band (a third low-passed at 3.4 to 7 kHz, a third high-passed at 100 to 300 Hz);
  vocal tract length (the mel bands scaled 0.88 to 1.12); and SpecAugment's masks (time masks at most 80 ms)
- **Labels** - the sentence's phones; CTC needs no alignment

### The Measurements

People and voices the training never hears, all of them:

- **people-dev** - LibriSpeech's dev-clean (40 other people) - chooses the best epoch and the decoder's settings
- **test-human** - LibriSpeech's test-clean (40 others again) - the measure (tools/testset.js)
- **test-general** - held-out sentences spoken by eight macOS voices (tools/testset.js)
- **test-commands** - voice-commands' bank dev phrases, the same eight voices - heard end to end, with the sound a
  page's voice detector keeps before the speech (tools/hear.js --lead-in)
- **commands-dev** - the same phrases spoken by eight other macOS voices - chooses the decoder's command settings (the
  phrases' weight)
- **everyday** and **everyday-dev** - everyday sentences (train/data/everyday.json - messages, reminders, questions),
  spoken by natural voices - macOS's, and the training's held-out ones, each set its own. **contributed** and
  **contributed-dev** - the same of sentences people wrote (train/data/contributed.json - Common Voice's volunteers',
  CC0), the better measure: a language model wrote everyday's, as it did much of the language model's text. None of their
  sentences is in the training's text. The dev sets choose the text, its share, and the decoder's settings
- **val-voice** - two of Phonon's voices held out (Bryony and Teddy), and two of Kokoro's (am_michael and bf_isabella)

The phone error rate (greedy decoding) first; then, with the words and language model, the word error rate; then the
commands found in the text.
