# Changelog

## 1.1.0 (2026-12-21)

- [bb3ccf6](https://github.com/craigahobbs/picohear/commit/bb3ccf6) - The phrases' weight is 0.93 with triples, 0.97 without - the most found with none acted no more than 1.0.1's on the sites' dev cases

- [c6e0917](https://github.com/craigahobbs/picohear/commit/c6e0917) - The decoder is 9% faster, its words the same: an ended word's history, triple, and language model score once for every next phone, and the beam's least score selected, not sorted

- [dcd6f9a](https://github.com/craigahobbs/picohear/commit/dcd6f9a) - The decoder takes the expected phrases' triples - the next words after two words, where the two narrow them: commands-dev 85.8% -> 90.4% found, none acted 0 -> 3 of 512

## 1.0.1 (2026-12-21)

- [fddb924](https://github.com/craigahobbs/picohear/commit/fddb924) - The decoder is faster - general speech 30% less time than 1.0.0's, with expected phrases 23% less: the beam chosen by its scores before the hypotheses are sorted, and the word histories' keys numbers

- [4e1134c](https://github.com/craigahobbs/picohear/commit/4e1134c) - The decoder recombines hypotheses with the same future, and a blank costs a little: people's word error 18.2% -> 16.2%, a site's commands found 87.4% -> 91.7% - the same size

## 1.0.0 (2026-12-21)

- [9470f23](https://github.com/craigahobbs/picohear/commit/9470f23) - initial release
