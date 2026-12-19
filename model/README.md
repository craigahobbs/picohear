# PicoHear's model

The package's two data files - `lib/index.js`'s `PicoHear` takes their bytes.


## picohear.safetensors - the network

Log-mel frames to the 39 ARPAbet phones (and CTC's blank), every 20 ms: a strided convolution, six residual blocks of a
dilated depthwise convolution and a pointwise one, 512 channels - 1,817,128 weights, batch norm folded into them,
quantized to 4 bits (each output channel's groups of 32 weights share a float16 scale). 1.04 MB.

Trained (`make train`, then `make quantize` and `make export`) for 20 epochs on 127 hours of speech:

- people: [LibriSpeech](https://www.openslr.org/12) train-clean-100 - 100.6 hours, 251 people reading (Panayotov,
  Chen, Povey, and Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015;
  CC BY 4.0)
- generated: the corpus's sentences (below) spoken by Phonon, PicoVox, and macOS voices

Then 3 epochs with its weights quantized as exported (quantization-aware). The best epoch of each was chosen on
LibriSpeech dev-clean.


## words.bin - the words and language model

The 40,000 most common words of 20.7 million words of text, and the filler sounds (`tools/fillers.js`), each with its
phones (PicoVox's G2P); and an interpolated Kneser-Ney word bigram, its 120,000 pairs that most change it kept. The text:
the sentences of ten Project Gutenberg books (public domain; `train/data/books.json`), and every 40th line of
LibriSpeech's language model text ([openslr.org/11](https://www.openslr.org/11) - 14,500 public domain books, those
LibriSpeech's dev and test sets read left out). 0.98 MB (0.51 MB with brotli).


## Results

Measured once on speech the training never heard, as the package hears it (the decoder's defaults):

| Test | Result |
| --- | --- |
| LibriSpeech test-clean (40 people reading) | 20.9% word error |
| A banking site's 302 command cases, eight macOS voices (voice-commands' bank) | 87.3% found, 0.4% wrong |
| ... its 64 cases that aren't commands | 0.4% acted on |

PLAN.md has the details: each run, the quantization, and the decoder's settings.
