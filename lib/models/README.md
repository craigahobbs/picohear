# PicoHear's Model

The package's two model files, as the modules it imports (`networkModel.js` and `wordModel.js` - each file's bytes as
base64, `tools/modelModule.js`).


## The Network - picohear.safetensors (networkModel.js)

Log-mel frames to the 39 ARPAbet phones (and CTC's blank), every 20 ms: a strided convolution, eleven residual blocks
of a dilated depthwise convolution (kernels of 9, dilations 1, 2, 4, 1, 2, 4, ...), a pointwise one, SiLU, and
squeeze-and-excitation (24 squeezed channels), 384 channels - 2,040,880 weights, batch norm folded into them, quantized
to 4 bits (each output channel's groups of 32 weights share a float16 scale; the depthwise kernels are float16). 1.25 MB.

Trained (`make train`, then `make quantize` and `make export`) for 40 epochs, its weights averaged, on about 137 hours
of speech, each source licensed to allow it:

- people: [LibriSpeech](https://www.openslr.org/12) train-clean-100 - 100.6 hours, 251 people reading (Panayotov,
  Chen, Povey, and Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015;
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) - the network was trained on it, unchanged but for its
  features)
- generated: the corpus's sentences (below), short fragments of them, filler sounds, and short replies, spoken by [Phonon](https://ollama.com/library/phonon) (Gradium's local
  text-to-speech model, through Ollama - its checkpoint `58f58601e4e8`: Apache 2.0, its model and voices),
  [PicoVox](https://github.com/craigahobbs/picovox) (MIT), and
  [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Kokoro-82M by hexgrad - Apache 2.0, its model and voices; its
  card says it was trained on permissive or non-copyrighted audio, some of it synthetic) voices - 36.0 hours; not
  macOS's, whose license is for personal, non-commercial use (they only measure, below)

Then 3 epochs with its weights quantized as exported (quantization-aware). The best epoch of each was chosen on
LibriSpeech dev-clean.


## The Words and Language Model - words.bin (wordModel.js)

The 40,000 most common words of 20.7 million words of text, and the filler sounds (`tools/fillers.js`), each with its
phones (PicoVox's G2P - "hmm" as it's said aloud, with a vowel); and an interpolated Kneser-Ney word bigram, its 120,000 pairs that most change it kept. The text:
the sentences of ten Project Gutenberg books (public domain; `train/data/books.json`), and every 40th line of
LibriSpeech's language model text ([openslr.org/11](https://www.openslr.org/11) - 14,500 public domain books, those
LibriSpeech's dev and test sets read left out). 0.98 MB (0.51 MB with brotli).


## Results

Measured on speech the training never heard, as the package hears it (the decoder's defaults - `tools/hear.js`,
then `tools/wer.js`; the commands with `tools/hear.js --lead-in`, then `tools/commands.js`):

| Test | Result |
| --- | --- |
| LibriSpeech test-clean (40 people reading) | 13.3% word error |
| A banking site's 302 command cases, eight macOS voices (voice-commands' bank), with the 0.3 s of sound before the speech that a page's voice detector keeps | 94.8% found, 0.4% wrong |
| ... its 64 cases that aren't commands | 0.4% acted on |
| The commands, each starting at its clip's first sample | 93.6% found, 0.6% wrong |

Version 1.1's network (1.05 MB - no squeeze-and-excitation, 20 epochs), on the same clips: 16.2% word error, 92.9% of the
commands found, 0.8% acted on, and 85.8% found at the first sample. The macOS voices are engines the training never
heard. Measured twice: the package's moment of silence before the speech was added after the first time (13.4%, 94.9%,
0.4%, and 74.2% at the first sample), and chosen on the development sets.

PLAN.md has the details: each run, the quantization, and the decoder's settings.
