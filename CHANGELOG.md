# Changelog

## 1.0.1 (2026-12-21)

- [fddb924](https://github.com/craigahobbs/picohear/commit/fddb924) - The decoder is faster - general speech 30% less time than 1.0.0's, with expected phrases 23% less: the beam chosen by its scores before the hypotheses are sorted, and the word histories' keys numbers

- [4e1134c](https://github.com/craigahobbs/picohear/commit/4e1134c) - The decoder recombines hypotheses with the same future, and a blank costs a little: people's word error 18.2% -> 16.2%, a site's commands found 87.4% -> 91.7% - the same size

## 1.0.0 (2026-12-21)

- [9470f23](https://github.com/craigahobbs/picohear/commit/9470f23) - initial release
