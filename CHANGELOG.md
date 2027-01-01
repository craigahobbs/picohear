# Changelog

## 1.2.0 (2027-01-01)

- [9211a08](https://github.com/craigahobbs/picohear/commit/9211a08) - The documents: everyday speech - its text, its network, and its measures

- [e3284b0](https://github.com/craigahobbs/picohear/commit/e3284b0) - Everyday speech: the words and language model with today's sentences, and the network tuned on everyday clips

- [32e75e8](https://github.com/craigahobbs/picohear/commit/32e75e8) - The everyday text, all of it - in runs/, which no target removes; its share measured again

- [99a553d](https://github.com/craigahobbs/picohear/commit/99a553d) - The everyday text: an answer the model stops in is asked for again

- [9b0b9b3](https://github.com/craigahobbs/picohear/commit/9b0b9b3) - People's sentences join the everyday text \(Tatoeba's and Common Voice's, CC0\), test sets of sentences people wrote, and everyday clips in the training speech

- [741e722](https://github.com/craigahobbs/picohear/commit/741e722) - The everyday text: answers are streamed \(a slow one timed out\), and every topic is asked about before any is again

- [fb78837](https://github.com/craigahobbs/picohear/commit/fb78837) - The everyday text: the model has a small context and is unloaded every 200 requests \(its memory grew past 100 GB\), and the word mix is tested - a filler has its own phones whatever the text's are

- [077ada0](https://github.com/craigahobbs/picohear/commit/077ada0) - Everyday speech is measured - two test sets of everyday sentences in natural voices - and the word file can mix in a local model's everyday sentences

- [be3d59f](https://github.com/craigahobbs/picohear/commit/be3d59f) - The network's small dense layers are plain loops - 3% faster on short commands, the same output

- [e349d46](https://github.com/craigahobbs/picohear/commit/e349d46) - The README, the design, and the model card describe the new network - and the plan has its results as it ships

- [794bd33](https://github.com/craigahobbs/picohear/commit/794bd33) - The package hears a moment of silence before every utterance, so speech that starts at the first sample keeps its first phone - 91.8% of commands-dev found without a lead-in \(70.7%\)

- [4e179c1](https://github.com/craigahobbs/picohear/commit/4e179c1) - The network made again, with its new block - 4 bits, its decoder's weights chosen again \(language model 0.75, blank penalty 1.5\), and "hmm" in the word file as it's said

- [d6b397a](https://github.com/craigahobbs/picohear/commit/d6b397a) - The corpus's pg1342 pinned again - Project Gutenberg revised it \(51,927 sentences in all, as before\)

- [15a9e28](https://github.com/craigahobbs/picohear/commit/15a9e28) - The test set speaks its commands itself, as voice-commands' validator does - without the validator's cache, it had none of them

- [7734367](https://github.com/craigahobbs/picohear/commit/7734367) - The training's runs are in runs/, which no make target removes - make superclean had removed them, and the plan's paused tunings with them

## 1.1.1 (2026-12-28)

- [2c30bca](https://github.com/craigahobbs/picohear/commit/2c30bca) - make cover covers tools/, too, with tests of each tool - and a test set with few held-out sentences has each of them once for a voice

- [19fc778](https://github.com/craigahobbs/picohear/commit/19fc778) - remove c8 - make cover uses Node's built-in test coverage \(javascript-build\)

- [57c0004](https://github.com/craigahobbs/picohear/commit/57c0004) - Training: a step is 18% faster, its output the same - SpecAugment's masks are made on the CPU and applied at once, and a batch's samples go to the GPU as integers

- [cb982ae](https://github.com/craigahobbs/picohear/commit/cb982ae) - Training: a run's seed \(--seed\), its weights' exponential moving average measured and kept \(--average\), and an intermediate CTC loss on the middle block's output \(--intermediate\) - for the network's next runs

- [a948b66](https://github.com/craigahobbs/picohear/commit/a948b66) - The test set keeps a commands clip it has copied - voice-commands' speech cache is in its build/, which its make clean removes

- [c0fb4e6](https://github.com/craigahobbs/picohear/commit/c0fb4e6) - PicoVox pinned at 2.0.13 - the training's labels and the word file are made by one version \(its pronunciation network retrained, 190 labels corrected, and its voices retrained\)

## 1.1.0 (2026-12-21)

- [bb3ccf6](https://github.com/craigahobbs/picohear/commit/bb3ccf6) - The phrases' weight is 0.93 with triples, 0.97 without - the most found with none acted no more than 1.0.1's on the sites' dev cases

- [c6e0917](https://github.com/craigahobbs/picohear/commit/c6e0917) - The decoder is 9% faster, its words the same: an ended word's history, triple, and language model score once for every next phone, and the beam's least score selected, not sorted

- [dcd6f9a](https://github.com/craigahobbs/picohear/commit/dcd6f9a) - The decoder takes the expected phrases' triples - the next words after two words, where the two narrow them: commands-dev 85.8% -> 90.4% found, none acted 0 -> 3 of 512

## 1.0.1 (2026-12-21)

- [fddb924](https://github.com/craigahobbs/picohear/commit/fddb924) - The decoder is faster - general speech 30% less time than 1.0.0's, with expected phrases 23% less: the beam chosen by its scores before the hypotheses are sorted, and the word histories' keys numbers

- [4e1134c](https://github.com/craigahobbs/picohear/commit/4e1134c) - The decoder recombines hypotheses with the same future, and a blank costs a little: people's word error 18.2% -> 16.2%, a site's commands found 87.4% -> 91.7% - the same size

## 1.0.0 (2026-12-21)

- [9470f23](https://github.com/craigahobbs/picohear/commit/9470f23) - initial release
