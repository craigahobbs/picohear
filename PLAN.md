# PicoHear Plan

The working plan: where the project stands, what is being done now, what comes next, the decisions, and the dead ends.
Keep it current - a result, a start or a stop, or a decision is written here when it happens.


## The Goal

Speech to text in pure JavaScript, about 2 MB in all (network, words, and language model), accurate enough that
voice-commands' regular expressions on its text find a site's commands - against Moonshine streaming tiny's 49 MB
(voice-commands' model before PicoHear).


## Where It Stands

2027-01-02 - nothing is being worked on. PicoHear 1.2.0 is published, and everything that uses it has it. Its model is 2.2 MB
(the network 1.25, the words 0.99), and the test sets, heard once:

| Test set | 1.2.0 |
| --- | --- |
| human (people reading books), word error | 13.4% |
| contributed (sentences people wrote, synthetic voices), word error | 18.9% |
| everyday (a language model's sentences, as much of the text is - it flatters), word error | 8.2% |
| commands, with the lead-in - found (none acted) | 95.4% (2 of 512) |
| commands, at the first sample | 94.8% (2) |

Its users, by voice-commands' validator, with PicoHear 1.1.1 and then 1.2.0 on the same speech (the dev cases 8 voices, the
held-out cases 28) - voice-commands 1.2.0 (published 2027-01-01, and its demo, the bank), adventure (deployed 2027-01-02),
and ollama-chat 1.8.4 (published 2027-01-02, its voice files vendored):

| Cases | Correct | None acted |
| --- | --- | --- |
| The bank's dev | 92.8% -> 95.3% | 3 -> 2 of 512 |
| The bank's held-out | 64% -> 67% | 4 -> 8 of 1,120 |
| adventure's dev | 85.7% -> 91.0% | 5 -> 5 of 656 |
| adventure's held-out | 69.8% -> 78.1% | 37 -> 38 of 1,400 |
| ollama-chat's dev | 91.4% -> 93.3% | 0 -> 2 of 784 |

ollama-chat's held-out cases weren't measured with 1.2.0 (1.1: 76.7%, 7 of 1,428). Worse with 1.2.0: answers over the
page's own loud speech, as it finishes (voice-commands' echo table: 93% -> 84% understood at -10 dB, 90% -> 83% with no echo
cancellation), and two short words of its tests ("Mom" missed by 4 of 8 voices, 2 before; "hey" by 3, none before).


## Next

Ideas, none started - each the user's decision. General speech comes first (the user's priority, 2027-01-02), in the
order proposed:

1. Measure people speaking naturally, at their own microphones - nothing does today (test-human's people read books, and
   the other sets' voices are synthetic). Common Voice's clips (CC0), by accent. Its sentences are in the word file's text,
   so the chosen clips' are removed from it first (as tools/everyday.js removes the test sets'), and the word file made
   again. And where the errors are now: with perfect phones everyday-dev was 10.6% of 26.2%, before the everyday text.
2. People's speech in more accents, in the training: Indian English voices' phone error was 15.5% on books and 21.0% on
   everyday sentences, where people-dev's is 7.7%. It widens the rule on training speech (people's is LibriSpeech's only).
3. More of the noises people make ("uh huh", "wow", "oops", "ha ha ha") in the training speech - tools/fillers.js has few.
   They are what the sites act on by mistake, and why the phrases' weight came down to 0.88. A blank that costs 1 is
   better on every sentence, and only the false acts rule it out. With 2, in one training run.
4. What dictation lacks besides accuracy: punctuation and capitals (the text is lowercase words), and a page's own names
   (contacts, say) heard in general speech without favoring its commands - today a word the phrases add is heard only with
   them, and a name that isn't in the 40,000 words is heard as words that are.
5. A larger teacher's outputs as the small network's targets, with train-clean-360 (CC BY 4.0, 23 GB). What it gains isn't
   known; the recordings alone could close only 1.2 points of phone error (RW-q4's gap between its training's people and
   new ones). The teacher's license has to let the model be MIT.
6. More than 2.2 MB: 14 blocks (25% more weights, about 0.3 MB) were 0.8 points of phone error better after 6 epochs -
   about a point of word error; a word file a megabyte larger was worth about 2 points, on books.

Then what a page hears that isn't its user:

7. Background sounds (the user's report, 2027-01-02: voice-commands needs a quiet room - papers rustling, or something set
   down, can be heard as a word - "a real barrier to usage"). It may cost general speech, too - not measured. Why, from the
   code and the data:
   - voice-commands' detector (lib/audio.js) goes by loudness alone: any sound 12 dB over the room's for 80 ms starts an
     utterance, and PicoHear hears it - with the site's phrases favored, so what it hears leans toward a command
   - the training never has a sound that isn't speech: each of the data's 95,427 clips has words (none teaches "nothing was
     said"), and the noise added to them is steady (white, pink, or brown - augment.py), not a rustle or a thud
   - nothing measures it: every none case is a spoken remark (1.2.0 hears nothing in silence, steady noise, or a click)

   In order, each measured before the next:
   - Measure: recorded sounds of a room (papers, a cup set down, keys, a door, a chair, a cough, a TV), through the
     detector as a page hears them - how often one starts an utterance, is heard as a word, and acts; and the commands
     with those sounds under, before, and after them. Some sounds to choose by, and others to test by.
   - Without retraining: transcribe returns only the text - with how sure the network was, a page could drop what isn't
     speech; and a detector that tells a voice from a sound (voice-commands').
   - In the training: sounds alone, with nothing to hear, and under and around the speech - their license has to let the
     model be MIT. In the same training run as 2 and 3.
8. Speech under speech - the page's own, as an echo, which 1.2.0 is worse at (above). The training has some (augment.py: a
   fifth of the clips have another talker's underneath, 10 to 30 dB down) - more of them, and louder.

For voice-commands: ordinal numbers in the match model ("the first conversation" - a number slot's words are numbers),
its compiler's and matcher's - 16 of ollama-chat's second batch of phrasings.


## The Scoreboard

Phone error rate (greedy), on voices the training never hears - val-voice is two held-out Phonon voices (it chooses the
epoch); macOS is eight macOS voices (another TTS family); people is LibriSpeech's test-clean (40 people reading):

| Run | Network | Speech | val-voice | macOS general | macOS commands | people |
| --- | --- | --- | --- | --- | --- | --- |
| A | 517K: log-mel, 6 blocks of 256 | 20 h: Phonon 35 voices, PicoVox 12 | 23.3% | 44.4% | 41.9% | 35.4% |
| B | A, the frames' first 20 cepstra (no pitch harmonics) | A's | 23.1% | 42.0% | 40.9% | 35.6% |
| D | A, dropout 0.1 | A's | 24.2% | 41.6% | 41.3% | 34.9% |
| W | 1.8M: A, 512 channels | A's | 18.1% | 41.1% | 39.8% | 31.4% |
| M | A's | 27 h: A's, and 19 more macOS voices (3 more engines) | 23.5% | 23.5% | 25.8% | 33.3% |
| WM | W's | M's | 18.2% | 20.3% | 22.5% | 29.8% |

Run A (2026-12-18, 30 epochs, 17 min): deletions are most of the errors on unheard voices (the network says blank when
unsure) - 21 to 33% of the phones of the macOS voices, against 6 to 11% on the held-out Phonon voices. Not speaking rate
(the macOS voices are within the training's). The likely cause: the training's voices are one family - PicoVox's are
distilled from Phonon's. Real people are closer to it than macOS's voices are. A blank penalty doesn't recover the
deletions (people: 35.4% at 0, 34.9% at 0.5, worse after) - the network doesn't hear those phones.

Runs B and D: neither the front end's pitch harmonics nor regularization is what keeps the network from hearing people
(both within half a point). Not kept - the speech is the next question.

Run W: capacity helps everywhere (people 35.4% to 31.4%), but the gap from the heard voices (val 11.9%) to people stays.

Run M: another synthesizer's voices teach the network that synthesizer - the macOS test voices (some of the same
engines) from 44.4% to 23.5% - and people hardly at all (35.4% to 33.3%). People are their own family. Their errors are
spread over every phone (stressed vowels and plain consonants too, not only the reductions the dictionary labels miss)
and every speaker (the best of the 40 at 24%, the worst 41%) - the network doesn't hear people.

Run WM - the best of synthetic speech alone (the wider network, every engine): people 29.8% (dev-clean's 40 other people
29.4%).

Word error rate (lib/decoder.js, tools/wer.js - the words and a bigram language model from the corpus's training
sentences, tools/words.js; its weight 0.8 and word bonus 2, tuned on val-voice; beam 64):

| Run | val-voice | people | macOS commands |
| --- | --- | --- | --- |
| A | 32.3% | 59.7% (4.6% of the words not in the word list) | 75.6% (8.1% not in the word list) |
| W | 25.7% | 53.7% | |

The beam matters (val-voice: 16 - 37.7%, 64 - 32.3%, 128 - 31.6%): the language model scores a word only at its end.

Commands found (tools/commands.js - the decoder's written text, voice-commands' text matcher, the bank site's dev cases
in the macOS test voices, 2416 cases; the bank site's phrases expected - then tools/phrases.js, now voice-commands'
compiler, lib/decoder.js's expect):

| Run | No phrases | Phrases 0.5 | Phrases 0.9 | Phrases 0.97 |
| --- | --- | --- | --- | --- |
| WM | 30.3% | 73.0% | 79.5% | 81.5% (wrong 0.2%) |
| R (epoch 4, people only - never heard a synthetic voice) | 8.7% | 37.0% | 42.5% | 44.7% |

Moonshine's text path on the same cases: about 80%. The misses: short utterances ("home" heard "10", "yeah" "you"),
and wordings outside the patterns.

- Every number (in each slot pattern's first phrase): no change (81.1%), kept - amounts like 1,200 need it.
- The page context's phrases only (the active commands', and the prefixes and suffixes): 81.1% vs 80.8% for all - about
  90% of the phrases are active in every context (the top-level commands). Dropped, for simplicity.
- The decoder kept only the likelier homophone at a word's end (by the word before), so "$200" was heard "to hundred
  dollars" - "two" lost to "to" before "hundred" could count. Every homophone is now a hypothesis: commands 81.4%
  (WM, weight 0.97), general text unchanged (W, people: 53.7% -> 53.8%), decoding about 25% slower.

Post-training quantization (R at epoch 3, people-dev): 8 bits 28.9% (free), 5 bits 29.7%, 4 bits 31.1%, 3 bits 38.1%.

The quantized export (export.py --bits; each output channel's groups of 32, a float16 scale each, fitted), as the
package hears (tools/hear.js) - run W, people-dev word error (beam 64, lm 0.8, bonus 2):

| Bits | Size | Word error |
| --- | --- | --- |
| 32 (float) | 7.27 MB | 53.3% |
| 8 | 1.95 MB | 53.3% |
| 5 | 1.27 MB | 53.6% |
| 4 | 1.04 MB (0.92 MB brotli) | 54.3% |
| 3 | 0.81 MB | 64.3% |

Run R (run A's network, 256 channels, people only - train-clean-100, 20 epochs): phone error people-dev 17.7%,
test-human 18.0% (WM, the best generated-speech run: 29.4%, 29.8%); macOS voices 28.3% (it never heard one). Its 4-bit
fine-tuning (R-q4: --init, --bits 4, 3 epochs at rate 0.0005): people-dev 18.3%. Word error, as the package hears (the
decoder tuned on people-dev with R's outputs: lm weight 0.7, word bonus 0, beam 64 - the optimum is flat from 0.6 to 0.7
and bonus 0 to 0.5):

| R export | Size | people-dev | test-human |
| --- | --- | --- | --- |
| float | 2.06 MB | 32.1% | 33.0% |
| 5 bits, post-training | 0.37 MB | 34.8% | |
| 4 bits, post-training | 0.30 MB | 35.6% | |
| 4 bits, fine-tuned (R-q4) | 0.30 MB | 31.7% | 32.3% |

The phrases' weight (0.97) was chosen on test-commands - against the rule. testset.js now makes commands-dev (the bank's
dev phrases spoken by eight macOS training voices), and it agrees - R-q4 (lm 0.7, bonus 0), commands found: no phrases
20.9%; weight 0.5 46.6%; 0.7 49.3%; 0.9 52.0%; 0.95 53.0%; 0.97 53.3% (wrong 0.6%); 0.99 54.5% (wrong 0.7%). Kept: 0.97
(fewer wrong). R never heard a generated voice - RW has.

Language model look-ahead (each trie node's best unigram below it, added while a word is partial, for pruning) - RW's
outputs, people-dev word error (lm 0.7, bonus 0): beam 16 31.0% -> 27.7%, 32 27.6% -> 26.0%, 64 25.8% -> 25.0%, 128
24.8% -> 24.4%. The weights, rechecked with it, are still flat at lm 0.6 to 0.8 and bonus -0.5 to 0.5. The decoder's
defaults are now beam 64, lm 0.7, bonus 0.

Run RW (512 channels, people and the generated speech, 127 h, 20 epochs - best epoch 18): phone error people-dev 13.0%,
test-human 13.4%, macOS voices 16.2% (general) and 19.5% (commands). Its 4-bit fine-tuning (RW-q4, 3 epochs): people-dev
13.3%. The commands sets now have the bank's "none" phrases, too (not commands - how often one acts), and commands-dev
chose the phrases' weight again (RW-q4: 0.9 86.7% found, 1.0% none acted; 0.97 88.5%, 1.0%; 0.99 89.1%, 1.8% - the
site's limit is 1%: 0.97). Every none that acted was "hmm" (heard "hey", "2") - the word list has no filler sounds.

The candidate, measured once on the test sets (the decoder's defaults; tools/hear.js - as the package hears):

| | Size | test-human word error | test-commands found (wrong, none acted) |
| --- | --- | --- | --- |
| RW float | 7.27 MB | 25.8% | |
| RW-q4 | 1.04 MB (0.92 MB brotli) | 26.0% | 83.2% (0.3%, 0.6%); no phrases 41.8% |
| R-q4 | 0.30 MB | 32.3% | |

With the word file (0.90 MB, 0.49 MB brotli), RW-q4 is about 1.4 MB served - Moonshine (H1) was 20.7 MB. Moonshine's
text path found about 80% of the same commands.

Fillers (tools/fillers.js: hmm, mm, mhm, huh, uh, um, ah, oh, er): the word list adds those the corpus lacks, and a site's
phrases include them all - RW-q4 on commands-dev: none acted 1.0% -> 0.2% (every one was "hmm"), commands found 88.7% ->
88.4%; people-dev word error unchanged (25.4%). A site's phrases now add their words when it loads (lib/words.js's
addWords) - the word file is the same for every site.

The expected phrases' look-ahead: a partial word was ranked by its best general unigram, and the phrases counted only
at its end - so a rare expected word was pruned mid-word ("dollars" after "fifty" heard as "dun's", "honest", "and";
"withdrawals" as "with all's"). Now a partial word after a context is the better of its general estimate (times the
general model's share, 0.03) and its context's expected next words' (lib/decoder.js's phraseLookahead). RW-q4 on
commands-dev: found 88.4% -> 91.5%, none acted 0.2% (unchanged), wrong 0.1%; people-dev with the bank's phrases expected
28.1% -> 28.0% (without them unchanged, 25.4%). The weight, swept again on commands-dev: 0.8 - 88.5% (0.0% none acted),
0.9 - 90.1% (0.8%), 0.95 - 90.9% (0.2%), 0.97 - 91.5% (0.2%), 0.99 - 92.1% (0.4%) - still 0.97; the beam: 32 - 90.9%, 64 -
91.5%, 128 - 91.7% - still 64. Measured once on test-commands: 87.6% found, 0.4% wrong, 0.4% none acted (85% before,
through voice-commands' validator).

A clip's first phone: the test sets' macOS clips start at their first sample, and the network loses the first phone
there ("can you" is "AE N Y UW" for all eight commands-dev voices - its K is there with 0.3 s before it). The page has
the voice detector's 0.3 s lead-in, so the saved outputs (tools/hear.js - no lead-in) understate it a little:
commands-dev end to end (the package, the bank's phrases) is 91.3% with no lead-in, 92.2% with 0.3 s of quiet noise
(none acted 7 of 512), 91.5% with 1 s.

The phrases' model, tried end to end (0.3 s lead-in) on commands-dev, and not kept - the counts, without joins, stay:

| Phrases' model | Found | None acted | "can you ..." found |
| --- | --- | --- | --- |
| Pair counts (as kept) | 92.2% | 7 of 512 | |
| Each pair once (each next word equally likely) | 91.6% | 9 | 47 of 64 |
| Once, and a prefix's last word to each command's first | 90.9% | 9 | 56 of 64 |
| Once, and those joins, and each command's last word to each suffix's first | 90.9% | 9 | 63 of 64 |

The phrases are the prefixes, the commands, and the suffixes apart, so "can you" before "transfer" isn't expected (heard
"a new transfer"); joining them finds those, but loses more elsewhere.

Where the errors are (2026-12-18, RW-q4): the network hears its own training speech (not augmented) about as well as
people it never heard - phone error people-train 11.7%, people-dev 12.9% (synthetic train 10.1%, val 11.1%; R: 16.7%,
17.8%). It is limited by its size, not its data: more of LibriSpeech (train-clean-360) can close only that 1.2 points,
unless the network grows. The word error (25.4%) was twice the phone error - the words and language model: ten books,
619K words, 22K of them; 4.7% of people-dev's words not in the list. With people-dev's missing words added (an oracle):
20.6%.

The language model's text, measured on people-dev (RW-q4, the decoder's defaults) - LibriSpeech's language model text
(openslr.org/11: 14,500 public domain books, those its dev and test sets read left out; 803M words) sampled every k-th
line, the vocabulary its most common words, the pairs kept by weighted difference (count x log of the pair's probability
over its backoff estimate - better than a count cutoff at a size):

| Text | Words | Pairs | Brotli | Word error (not in the list) |
| --- | --- | --- | --- | --- |
| Ten books, 619K words (before) | 22K | 216K | 0.49 MB | 25.4% (4.7%) |
| ... and train-clean-100's transcripts (dev's and test's books left out) | 36K | 441K | | 21.9% (2.6%) |
| Every 40th line, 20.7M words | 60K-100K | 670K-1.07M, seen twice or more | 1.4-1.9 MB | 18.7-19.2% |
| ... | 60K | 180K | 0.77 MB | 19.8% |
| ... | 40K | 300K | 0.80 MB | 19.9% |
| ... | 25K-40K | 120K-220K | 0.51-0.54 MB | 20.8-21.2% |
| Every 10th, 80M words | 30K-50K | 70K-180K | 0.51-0.52 MB | 20.8-21.1% |

Kept: every 40th line, 40K words, 120K pairs (tools/words.js) - 0.51 MB with brotli, the word file's size before;
people-dev 20.8%. The decoder's weights, swept again, are flat (lm 0.6 21.2%, 0.7 20.8%, 0.8 and 0.9 20.7%, 1.0 21.0%;
bonus 0.5 21.0%) - unchanged. Commands-dev: 91.4% found (91.5% before), 0.4% none acted (0.2% - 2 of 512, 1 before).
Decoding is about 18% slower (people-dev 84 s, 71 s before). Measured once on the test sets: test-human 26.0% -> 20.9%;
test-commands 87.3% found, 0.4% wrong, 0.4% none acted (87.6%, 0.4%, 0.4% before). The books lack today's words -
email, online, website, app, login, download, video, upload - a site's phrases add its own (addWords).

The corpus: pg84 (Frankenstein) is pinned but no source matches its SHA-256, so corpus.js skips it - the corpus is
the other books' 51,927 sentences.

Deeper, not wider (run RWD, 2026-12-18): RW's weights as 11 blocks of 384 channels (train.py --dilations
1,2,4,1,2,4,1,2,4,1,2 - 1.82M weights, as RW), 97 frames of context to RW's 57, the same speed in JavaScript (400 ms
for 10 s of audio). Phone error, people-dev: 11.2% (RW 13.0%); its 4-bit fine-tuning (RWD-q4, 3 epochs) 11.4% (RW-q4
13.3%). On the dev sets: people-dev word error 20.8% -> 18.7% (float 20.3% -> 18.5%); commands-dev found 91.7% ->
90.0% as tools/hear.js hears (no sound before the speech), but end to end, with the 0.3 s of quiet noise before the
speech that the page's voice detector keeps (as voice-commands' validator), 92.6% -> 94.0%, none acted 7 -> 3 of 512.
Its misses without the lead-in were mostly the first word ("can you" heard as "a new") - its wider context reaches
further into the padding before the speech. The phrases' weight, swept again without the lead-in (0.9 88.3%, 0.95
89.4%, 0.99 90.7%), stays 0.97. Measured once on the test sets:

| 4-bit network | test-human word error | test-commands found (wrong, none acted) | ... end to end, with the lead-in |
| --- | --- | --- | --- |
| RW-q4 | 20.9% | 88.1% (0.4%, 0.4%) | 90.5%, none acted 5 of 512 |
| RWD-q4 | 19.1% | 88.2% (0.4%, 0.4%) | 92.0%, none acted 2 of 512 |

Kept: RWD-q4 is the package's network (0.91 MB with brotli, as RW-q4). tools/hear.js still hears without a lead-in -
it understates a deep network's commands; measure commands end to end, too.

Deeper still (run RWE, 2026-12-19): 16 blocks of 320 channels (dilations 1, 2, 4 repeating; 1.82M weights), 145 frames
of context, the same speed. Phone error people-dev 10.9% (RWD 11.2%); 4 bits (RWE-q4) 10.9% (RWD-q4 11.4%). Dev:
people-dev word error 18.7% -> 18.0%; commands-dev end to end 94.0% -> 93.6%, none acted 3 and 3 of 512. Test, once:
test-human 19.1% -> 18.5%; test-commands end to end 92.0% -> 92.3%, but none acted 2 -> 6 of 512 - five "hmm", heard
as "home" or "2". voice-commands' dev cases agreed: 92.1% correct either way, none acted 2 -> 6 of 512 (five "hmm",
three with a question open) - over the site's 1%, so its validation fails. Not kept: depth's gain is leveling off at
this size (13.0% -> 11.2% -> 10.9%), and "hmm" heard as a command is worse than a little more general word error.

Quantization-aware fine-tuning (train.py --init <best.pt> --bits 4): the weights' forward values quantized as the export
stores them, their gradients straight through - its 4-bit export matches its float network to 1e-3 (R-q4 and RW-q4,
above).


## Only MIT-Compatible Training Speech (Done)

Run P (2026-12-20): every license in the project is MIT, so the model may train only on speech whose license allows
that - LibriSpeech (CC BY 4.0), Phonon (Apache 2.0), and PicoVox (MIT). The kept network (RWD-q4) heard 19 macOS voices
(about 7 of its 127 hours), whose license is for personal, non-commercial use: tools/speech.js no longer has them. Run
P is RWD's network and settings on the rest (about 121 hours), its data made again from scratch (make corpus speech
people testset - the earlier data was removed). Run M expects little loss on people (macOS voices taught it macOS's
voices, not people) and more on the macOS test voices, which share engines with those it heard. macOS's voices still
measure (test-general, test-commands, commands-dev, and voice-commands' validator) - measuring isn't training.

Results: phone error people-dev 11.2% (RWD 11.2%), test-human 11.7%; its 4-bit fine-tuning (P-q4, 3 epochs) people-dev
11.5% (RWD-q4 11.4%). macOS's voices, which it never heard, phone error test-general 24.4%, test-commands 27.4% (RW:
16.2%, 19.5%). As the package hears (lib/models/networkModel.js, the decoder's defaults; RWD-q4 the same way):

| 4-bit network | people-dev word error | test-human | commands-dev, end to end (none acted) | test-commands, end to end (none acted) |
| --- | --- | --- | --- | --- |
| RWD-q4 | 18.7% | 19.1% | 94.0% (0.6%) | 92.0% (0.6%) |
| P-q4 | 18.6% | 19.5% | 79.7% (0.4%) | 86.4% (1.4%) |

End to end is tools/commands.js on outputs heard with the validator's quiet noise around the speech (0.3 s before, 0.5
s after); without it, P-q4 finds commands-dev 64.7% and test-commands 68.7% (RWD-q4 90.1%, 88.2%) - mostly the first
word lost ("check my balance" heard "it my balance"): macOS's say starts speaking at its first sample, and RWD heard 19
of its voices. voice-commands' validator (its 8 quick voices): the bank's dev cases 92% -> 86% correct, none acted 0%
-> 1% (under its 90% bar); the held-out cases 64% -> 62%; ollama-chat's dev cases 91% -> 89%, none acted 0% - most of
it one older macOS engine (Grandma UK 97% -> 82%; the rest within a few points, either way). The decoder, swept on commands-dev, doesn't recover it
(phrase weight 0.99 67.1%, 0.995 68.3% - more none acted; beam 128 66.3%; lm weight 0.6 62.8%, 0.9 66.8%).

Kept: P-q4 is the package's network - people hear as before; macOS's voices, and the commands they say, measure worse
without their engines in the training. Next: more voices whose licenses allow it (the augmentation already varies
speed, silence, the room, noise, and the vocal tract's length).

Run K (2026-12-20): P's data and settings with Kokoro's voices added - Kokoro-82M (Apache 2.0, its model and voices),
its 28 American and British voices (two held out), 300 clips a voice, speaking the corpus's phones with their stress
(tools/voices/kokoro.js) - the generated speech 17.8 -> 26.5 hours, about 130 in all. The speech tool's engines are
now voice sources (tools/voices/), so better voices can be swapped in; Kokoro's files are downloaded at a pinned
revision when it speaks, and ONNX Runtime (MIT) is installed only for it (build/speech/). Phone error: people-dev
10.8%, test-human 11.2% (P 11.2%, 11.7%); K-q4 people-dev 11.0% (P-q4 11.5%, RWD-q4 11.4%); macOS's voices
test-general 23.9%, test-commands 27.0% (P-q4 24.4%, 27.4%). As the package hears:

| 4-bit network | people-dev word error | test-human | commands-dev, end to end (none acted) | test-commands, end to end (none acted) |
| --- | --- | --- | --- | --- |
| RWD-q4 | 18.7% | 19.1% | 94.0% (0.6%) | 92.0% (0.6%) |
| P-q4 | 18.6% | 19.5% | 79.7% (0.4%) | 86.4% (1.4%) |
| K-q4 | 17.8% | 18.2% | 79.3% (0.4%) | 87.4% (0.6%) |

voice-commands' validator (8 voices): the bank's dev cases 86% -> 87% correct, none acted 7 -> 3 of 512 (RWD 92%, 2);
the held-out cases 62% (RWD 64%), with 28 voices 56% -> 57% (RWD 66%); its slots model 94% -> 89% (160 utterances);
ollama-chat's dev cases 89% -> 90%, none acted 0% (RWD 91%) - it passes again.

Kept: K-q4 is the package's network - the best on people (test-human below even RWD's), and as good as P or a little
better on macOS's voices. Kokoro's voices didn't bring back what macOS's voices taught: they're another kind of
synthetic speech. Next, if the commands matter more than people: more engines and voices (a voice source each), or
more of each voice's clips in commands' length.


## The Review Before 1.0

2026-12-21 - the whole project reviewed before its first release. The gate passes; the package's model modules are
build/model/'s files, and the export of run K's checkpoint again is the same file; lib/features.js and lib/model.js
against PyTorch on a clip - the same greedy phones (log-probabilities within 0.01). The published numbers, measured
again from the package's model modules (lib/models/), are the same: test-human 18.2% word error (people-dev 17.8%);
test-commands end to end 87.4% found, 0.5% wrong, 0.6% none acted - and 70.5% found without the lead-in.

- The end to end measurement was a script in build/ (make clean would have removed it): it is now tools/hear.js
  --lead-in - the validator's quiet noise, 0.3 s before the speech and 0.5 s after; its outputs are the script's, byte
  for byte.
- Phonon's checkpoint is pinned (tools/voices/phonon.js - digest 58f58601e4e8, PicoVox's pin): that checkpoint and its
  voices are Apache 2.0 (ollama show phonon --license - both licenses), and the speech tool asked for "phonon",
  whichever checkpoint Ollama had.
- The corpus's books: twelve were pinned and ten are the corpus - pg84 (above) and pg2852 too, whose Gutenberg texts
  were revised and whose Wayback Machine captures answered 429 (its rate limit), so corpus.js skipped them; on a day
  the captures answered, make corpus would have made another corpus than the model's. The pins are now the ten
  (train/data/books.json), and corpus.js stops at a book no source matches - the sentences are the same file. The two
  can be pinned again at a retraining.
- The README, read as a stranger would: English (it never said); the lead-in (the commands found are 87.4% with it,
  70.5% without); expected phrases' memory (60 MB loaded, 100 MB with phrases - a second decoder); and the word list's
  age - email, online, website, app, login, download, upload, video, delete, folder, weekend, wifi, and laptop aren't
  in it, and general speech (expected: false) doesn't hear a word the phrases add. Next, for general speech: today's
  words (the decision of 2026-12-18 - a local LLM's sentences).
- Not checked: the word file made again (make words) - LibriSpeech's language model text was removed with the earlier
  data, and its mirror didn't answer. make words downloads it (1.5 GB) the next time it runs.
- Later that day, downloads/ was gone - removed while the release was prepared (as make superclean removes it), and
  with it the data, LibriSpeech, and the runs' checkpoints (K's and P's; no copy is left). The package's model
  (lib/models/) is what remains of run K - the package doesn't need the rest, and the gate passes on a clean build. A
  retraining makes the data again (make corpus speech people testset - hours) and trains another network, not K's bit
  for bit.
- The package's errors: a phrase that isn't its words (or its words and their phones), phrases that aren't a list, and
  a Resampler's rate that isn't a positive number (0 looped forever) threw the engine's errors, or none - now PicoHear's.


## After 1.0: Where the Word Error Is

2026-12-21 - general speech's accuracy, investigated with what the superclean left: the package's model, its saved
outputs for people-dev, test-human, and test-commands (tools/hear.js's - people-dev's and test-human's are kept in
downloads/measure/, which make clean keeps: people-dev's audio is make people's), and LibriSpeech's language model text,
downloaded again. No speech and no checkpoint, so nothing here retrains. The decoder was a scratch copy - lib/ is as
released. People-dev chose; test-human was measured once for a row.

Where people-dev's 17.8% is (substitutions 13.2%, deletions 2.0%, insertions 2.5%):

- The network's hearing is most of it: with perfect phones (each labeled phone a frame, a blank between) the decoder's
  word error is 4.4% - 2.1% with people-dev's 600 missing words added. The network's greedy phone error is 11.0%
  (deletions 2.6%, insertions 1.4%); over the runs, a point of phone error has been about 1.2 points of word error.
- The search: beam 64 17.8%, 128 17.1%, 256 16.8%, 512 16.5%, 1024 16.4% - and better words are often in the beam (the
  best of the 64 best hypotheses: 13.2%; of the 256 best: 10.5%).
- The words: 1.6% of people-dev's words aren't in the list - 8.9% of the errors (added, an oracle: 16.5%). Homophones
  ("to", "too", "two") are 4.3% of the errors. The most common errors are short words - "in" and "and", "a" and "the",
  "is", "as", and "his".
- The speakers: 9.9% to 30.9% (the median 17.4%). Clips of one to five words: 27.5%.

The decoder, measured (the released network and word file; beam 64 but for the last row):

| Decoder | people-dev word error | test-human |
| --- | --- | --- |
| As released (lm 0.7) | 17.8% | 18.2% |
| Recombination | 16.5% | 16.9% |
| ... and a blank penalty of 1, lm 0.9 | 15.7% | 16.0% |
| ... and beam 128 | 15.5% | |

- Recombination: of the hypotheses with the same last word at the same node of the word tree, the best only is kept -
  with a bigram their futures are the same, so the beam holds 64 different futures (beam 32 with it, 17.0%, is better
  than beam 128 without). The same speed. The weights, swept again with it, are flat (lm 0.6 16.8%, 0.7 16.5%, 0.8
  16.4%, 0.9 16.5%).
- A blank penalty: the network says blank too readily, and 1 subtracted from the blank's log-probability each frame,
  with the language model's weight 0.9, corrects it (at lm 0.7: penalty 0.5 16.2%, 1 16.1%, 1.5 16.4%, 2 17.1%; at
  penalty 1: lm 0.8 15.9%, 0.9 15.7% - and with a word bonus of -0.5, lm 0.9 15.65%, 1.0 15.8%). Without recombination
  the penalty gains less (17.8% -> 17.1%). Each phone's score over its prior, too: 15.5% at its best - not worth 39 more
  numbers.
- The commands - test-commands with the lead-in, an indication and not a choice (commands-dev went with the data): the
  release finds 87.4%, 0.5% wrong, 3 of 512 none acted. Recombination: 89.9%, 0.3%, 7 - at phrase weight 0.95, 89.3%,
  0.3%, 2. With the blank penalty and lm 0.9 too: 92.8%, 0.4%, 9 - at phrase weight 0.9, 91.4%, 0.3%, 6; without the
  lead-in, 82.6% found (the release 70.5%). More commands found, and more speech that isn't one acted on: the phrases'
  weight has to be chosen again on commands-dev (make testset).

The language model's ceiling: the 256 best hypotheses (beam 256, the blank penalty, lm 0.9 - people-dev 15.9%,
test-human 16.3%) rescored with the whole text's counts (844M words - each pair and triple the hypotheses need, smoothed
toward the shorter): pairs 14.1% (test-human 14.7%), triples 13.0% (13.7%). All the text's pairs are worth 1.8 points -
the table above's million pairs (1.4-1.9 MB) were worth about 2 - and its triples one more, at many times the size.

The word file, made again (make words - the review's unchecked item): not the released file. The same words, pairs, and
probabilities, but 989 words' phones differ ("nobody" is N OW B AH D IY in the released file and N OW B AA D IY now;
"friday" F R AY D EY and F R AY D IY). The labels are PicoVox's, and its version isn't pinned (package.json's ~2.0 and
the build's 7-day rule: 2.0.10 is installed today, 2.0.13 is the latest) - the released word file has another version's
labels than today's. The word error is the same (people-dev 17.8%, test-human 18.1%). At the next retraining: PicoVox
pinned exactly, and the word file and the training's labels made by the one version.

The decoder, in the package (2026-12-21): lib/decoder.js recombines, and its decode has a blank penalty (blankPenalty,
1). The test sets were made again (make testset - test-commands' outputs the same as before, byte for byte), and
commands-dev chose with people-dev - commands-dev with the lead-in and the bank's phrases (found, wrong, none acted of
512), each with recombination:

| lm weight | Blank penalty | Phrases' weight | commands-dev found (wrong, none acted) | No phrases | people-dev |
| --- | --- | --- | --- | --- | --- |
| 0.7 | 0 | 0.97 | 83.5% (0.6%, 0) | 24.5% | 16.5% |
| 0.7 | 1 | 0.97 | 84.8% (0.3%, 0) | 25.0% | 16.1% |
| 0.8 | 1 | 0.95 | 85.1% (0.3%, 0) | | |
| 0.8 | 1 | 0.97 | 86.1% (0.3%, 0) | 25.3% | 15.9% |
| 0.8 | 1 | 0.99 | 88.2% (0.5%, 2) | | |
| 0.8 | 0.5 | 0.97 | 86.1% (0.5%, 3) | 25.3% | |
| 0.9 | 1 | 0.95 | 86.5% (0.4%, 2) | | |
| 0.9 | 1 | 0.97 | 87.5% (0.4%, 3) | 25.4% | 15.7% |

The released decoder found 79.3% (2 none acted). More language model weight finds more commands and acts on more speech
that isn't one (every row at 0.9 acts on some; none at 0.7), and the text without the phrases is the same either way
(the commands' words aren't the books' - "show page two" is "so page two" at 0.9 for PicoVox's voice). Kept: lm weight
0.8, blank penalty 1, the phrases' weight still 0.97 - the most found with none acted on. Measured once on the test
sets, as the package hears:

| Decoder | people-dev | test-human | commands-dev, end to end (wrong, none acted) | test-commands, end to end (wrong, none acted) |
| --- | --- | --- | --- | --- |
| 1.0.0's | 17.8% | 18.2% | 79.3% (none acted 2 of 512) | 87.4% (0.5%, 3 of 512) |
| Recombination, blank penalty 1, lm weight 0.8 | 15.9% | 16.2% | 86.1% (0.3%, 0) | 91.7% (0.4%, 6) |

Without the lead-in: commands-dev 75.6% found, test-commands 81.7% (70.5% before). Test-commands' six none acted are
three clips - "hold on" heard "well done" by one voice (four cases, a context each), "um" heard "no", and "can you hear
me" heard "can you home" - 1.2%, over voice-commands' 1%. The time, on the decoder's workload (build/pgo/bench.mjs - 200
of people-dev's clips, and 400 of test-commands' with their phrases expected): general speech the same as 1.0.0's (5.3
s), with phrases 5% more (2.83 s, 2.73 s) - and then optimized, its output the same: the beam's least score found by
sorting the scores alone, and the hypotheses below it left out before they're sorted (13% less time); the word
histories' keys numbers, not strings (15% less) - general speech 3.83 s and with phrases 2.09 s, 30% and 23% less than
1.0.0's.

1.0.1, published (2026-12-21), with voice-commands' validator (its 8 voices; the held-out cases 28) - each before with
1.0.0, then 1.0.1, the same cached speech: the bank's dev cases 89.8% -> 91.7% correct, none acted 6 and 6 of 512 (the
same six - "hold on", "um", and "can you hear me" - 1.2%, over its 1%, with either: the match model's, not the
decoder's); the held-out cases 60.4% -> 62.6%, none acted 4 -> 3 of 1120; adventure's dev cases 85.0% -> 86.9%, none
acted 1 -> 2 of 320 ("uh huh" heard "enter"). voice-commands' gate and browser test pass. adventure's site serves 1.0.1.
ollama-chat's dev cases 91.0% -> 92.9%, none acted 0 and 0 of 440 - it passes either way; ollama-chat 1.8.1 vendors
1.0.1.

The bank's match model, after (voice-commands 1.0.1, prepared): "well done" isn't a compliment, so "hold on" heard as it
doesn't act - the dev cases 91.4% correct (91.7%), none acted 2 of 512 (0.4% - "um" heard "no", "can you hear me" heard
"can you home"), the held-out cases the same (62.6%, 3 of 1120); its demo site serves 1.0.1. Adventure's dev cases stay
86.9% - its match model has no gap to fill: of its 239 misses, none was heard right (the bank's: 8 of 208, "well done").
83 of its 207 not acted on (4.6% of its 1,824 commands; the bank's 55, 2.3%) were heard as a path of the phrase model's
pairs, start to end, that is no command's phrase - "row the boat" heard "row the bed", "what do I have" heard "what do I
am" - which only a phrase model with more context than pairs can turn back into phrases; adventure needs 57 more to pass
90%.

Where the commands' misses are (2026-12-21): the bank's held-out cases (written from its choice model alone, 28 voices)
split by whether the match model has the phrasing - 70% of them are in it, and 88.1% of those are acted on correctly;
of the 30% that aren't, 3.6%. Of the 37 points lost, 29 are the match model's coverage and 8 the hearing. Coverage is
the sites' (voice-commands' voice-match-model skill): for adventure and ollama-chat, agents that saw only the choice
model wrote held-out cases (each site's test/voice-heldout.json - none before) and a second batch of phrasings, the
batch's missing forms went into the match models, and the batch into the dev cases. With 1.0.1, before and after, 28
voices:

| Held-out cases | In the match model | Correct when in it | Correct | 8 voices | None acted |
| --- | --- | --- | --- | --- | --- |
| adventure, before | 75.9% | 76.8% | 58.7% | 64.5% | 41 of 1400 |
| adventure, after | 89.5% | 75.4% | 67.6% | 75.1% | 40 of 1400 |
| ollama-chat, before | 72.5% | 87.9% | 65.5% | 68.8% | 9 of 1428 |
| ollama-chat, after | 83.4% | 87.3% | 73.9% | 78.5% | 8 of 1428 |

Adventure's held-out remarks act 2.9% of the time with either match model - over the sites' 1% (not tuned on: they're
held out). The phrasings no pattern can take are ordinals ("the first conversation" - a number slot's words are
numbers), 16 of ollama-chat's batch: a voice-commands change.

The phrase model's triples, a prototype (scratch copies of the decoder and voice-commands' compiler - nothing
released): the compiler counts each expected phrase's triples, and across the joins (a prefix's last two words and a
command phrase's first, a prefix's last word and a command phrase's first two; the same for the suffixes); where the
phrases have the two words before, the phrases' part of the language model is the triple's share x the triple's
probability + the rest x the pair's, and the decoder recombines on the word before, too, there only (elsewhere, as
before). The dev cases (adventure's first 228 phrasings, the bank's), 8 voices, the same cached speech:

| Triples' share | Phrases' weight | adventure correct (none acted of 320) | the bank's (of 512) |
| --- | --- | --- | --- |
| none (1.0.1) | 0.97 | 86.9% (2) | 91.4% (2) |
| 0.5 | 0.97 | 88.0% (4) | 92.7% (3) |
| 0.8 | 0.97 | 88.5% (4) | 93.5% (4) |
| 1 | 0.97 | 89.5% (5) | 93.5% (4) |
| 1, pruned | 0.97 | 89.4% (6) | 93.6% (5) |
| 1 | 0.95 | 88.4% (5) | 93.0% (4) |
| 1 | 0.9 | 86.8% (1) | 92.0% (5) |

Two points more found, and two or three more "none" acted ("uh huh" heard "enter", "can you hear me" heard "can you
help me"). Their size: adventure's 243K triples (7.8 MB as JSON; its pairs 0.45 MB); pruned to the contexts that narrow
the next words (fewer than the pair's) with each distribution to 2 digits, 138K, in 12,950 contexts that share 442
distributions - a table of contexts and one of distributions is about 0.45 MB (the bank's, 0.15 MB). Not yet measured
on commands-dev, which chooses.

The phrase model's triples, in the package (picohear 1.1.0, published - 2026-12-21): voice-commands' compiler counts
them - each phrase's, and across the joins (a one-word command phrase after a prefix takes a suffix, as its pairs have
it - the prototype missed it) - and picohear's phraseTriples keeps the two words that narrow the next words (fewer than
the pairs have after the second), each probability to two digits, two words with the same next words sharing them:
adventure's 18,270 two words share 625 distributions, 61 KB with gzip (its pairs 95 KB); the bank's and ollama-chat's
about 22 KB. Where the phrases have the two words before, the phrases' part of the language model is the triple's
(commands-dev, at 0.97: the triple's alone 90.2% found, mixed with the pair's 89.1% at 0.8 and 88.2% at 0.5), and the
hypotheses recombine on their last word and its triple's distribution. General speech is the same, word for word, and
the time the same - then 9% less (an ended word's scores once for every next phone, and the beam's least score
selected, not sorted). The phrases' weight, chosen with triples on commands-dev and the sites' dev cases (8 voices,
the same cached speech - correct, and none acted):

| Phrases | Weight | commands-dev (of 512) | adventure (of 656) | the bank (of 512) | ollama-chat (of 784) |
| --- | --- | --- | --- | --- | --- |
| Pairs (1.0.1) | 0.97 | 85.8% (0) | 84.1% (5) | 91.6% (3) | 89.4% (2) |
| Pairs | 0.99 | 87.8% (2) | 85.6% (10) | 92.5% (4) | 90.3% (3) |
| Triples | 0.9 | 88.2% (3) | 84.7% (5) | 92.1% (4) | 90.9% (0) |
| Triples | 0.93 | 88.6% (3) | 85.6% (5) | 92.8% (4) | 91.4% (1) |
| Triples | 0.95 | 89.4% (3) | 86.4% (7) | 93.1% (4) | 92.0% (1) |
| Triples | 0.97 | 90.4% (3) | 87.5% (11) | 93.6% (4) | 92.5% (3) |

Triples hold the phrases more closely, as more weight does - at equal none acted they find 1 to 2.5 points more (the
remarks they take: "I'm going to grab a snack" heard as take, "ha ha ha", "how much money do you have" as the balance
command's "how much money do I have" - commands-dev's three). Kept: 0.93 with triples, 0.97 without (a model without
triples is decoded as 1.0.1 decodes it) - the most found with none acted no more than 1.0.1's on every site (at 0.95,
adventure acts on 7 - 1.1%, over voice-commands' 1%). Measured once, 1.0.1's defaults and 1.1's: test-commands 91.5%
-> 92.9% found (none acted 2 -> 4 of 512); the held-out cases, 28 voices:

| Held-out cases | Correct | 8 voices | None acted |
| --- | --- | --- | --- |
| The bank's, 1.0.1 | 62.5% | 66.1% | 4 of 1,120 |
| The bank's, 1.1 | 64.2% | 67.2% | 4 of 1,120 |
| adventure's, 1.0.1 | 67.6% | 75.3% | 38 of 1,400 |
| adventure's, 1.1 | 70.0% | 75.8% | 41 of 1,400 |
| ollama-chat's, 1.0.1 | 73.9% | 78.4% | 7 of 1,428 |
| ollama-chat's, 1.1 | 76.7% | 79.9% | 7 of 1,428 |

Released in order - voice-commands' compiler imports phraseTriples: picohear 1.1.0, then voice-commands 1.1.0 (with
picohear ~1.1 - its unpublished 1.0.1 folded in), both published; voice-commands' demo and adventure's site redeployed
with both, and ollama-chat 1.8.3 published (its voice files vendored from them).

What was left then - a larger word file, and ordinal numbers in the match model - is in Next, above.


## The Network Again (Done)

2026-12-21, started - the network is 11 of the 15.9 points of word error left (the user's decision: improve it). It
hears its own training speech almost as badly as new people's (11.7% and 12.9%, RW-q4), so it is short of weights, or of
training, not of speech. The data was made again from scratch - 127.2 hours to train on (people 100.6, generated 26.6),
with PicoVox pinned at 2.0.13 (912 of the corpus's 51,927 sentences have other phones than 2.0.10's). What a new network
has to beat is the released one (K-q4), measured again on the dev sets: people-dev's word error 15.9%, and commands-dev
end to end 88.6% found, 3 of 512 none acted. In order (revised before the first run - full runs of about 2 hours for
each candidate would have taken days):

1. Screening - each candidate alone, 6 epochs, against two baselines (run K's recipe, two seeds: their difference is
   what doesn't count), by people-dev's phone error: an intermediate CTC loss (train.py --intermediate 0.3 - a second
   loss at the middle block), a learning rate of 0.004 (0.002 was never swept), 14 blocks (not 11), depthwise kernels
   of 9 (not 5), SiLU for ReLU, and squeeze-and-excitation (the utterance's average scales each block's channels). Each
   run measures its weights' average, too (--average 0.9995 - averaging doesn't change the training).
2. 3 bits: with its scales a weight is 4.5 bits at 4 bits and 3.5 at 3, so 1.04 MB holds 2.3M weights at 3 bits - the
   14 blocks - if they gain more than the bit loses (a baseline tuned at each).
3. The winners together, 6 epochs, then one full run - 40 epochs, with averaged weights (every run's best epoch was near
   its last) - tuned, and measured as the package hears. The test sets once, if it is kept.

The screening (2026-12-21) - people-dev's phone error after 6 epochs, the network's and its weights' average's:

| Run | Network | Average |
| --- | --- | --- |
| Baselines (run K's recipe, seeds 1 and 2) | 15.47%, 15.46% | 15.78%, 15.66% |
| Squeeze-and-excitation (24 squeezed channels in each block - 11% more weights) | 13.56% | 13.92% |
| Learning rate 0.008 (0.002) | 13.78% | 14.03% |
| Learning rate 0.004 | 14.05% | 14.31% |
| SiLU for ReLU | 14.46% | 14.73% |
| 14 blocks (11 - 24% more weights) | 14.55% | 14.91% |
| Learning rate 0.016 | 14.58% | 14.93% |
| Depthwise kernels of 9 (5 - 1% more weights) | 15.14% | 15.54% |
| Intermediate CTC loss, 0.3 | 15.37% | 15.73% |

The baselines differ by 0.01 points; within 0.2 is taken as noise. All but the intermediate loss win (dropped). What the
utterance's average says is worth twice what three more blocks are, for half the weights. Six epochs end far from where
a full run does (run K: 10.8% in 20), so what learns faster is favored. The learning rate's best is near 0.0067 (a
parabola through the last three) - 0.006 from here, as a longer run prefers a lower one.

3 bits: the first baseline tuned at 4 bits (3 epochs) 15.3%, at 3 bits 16.7% - 1.4 points for the bit, 0.9 for the 14
blocks it would pay for. Dropped (3 bits were still gaining at the last epoch - a longer tuning wasn't tried): 11 blocks
at 4 bits, and 14 only in a bigger package.

The winners together (a rate of 0.006, SiLU, squeeze-and-excitation, kernels of 9 - 2.05M weights, about 1.17 MB at 4
bits to today's 1.04): 10.65% after 6 epochs (its average 11.07%) - the gains add up, and run K's 20 epochs reached
10.8%. As the package hears (a scratch copy of lib/model.js with the block - on the released network, its scores and
greedy phones are the package's), the average unquantized: people-dev's word error 14.8% (15.9% released), commands-dev
90.6% found (88.6%), but 12 of 512 none acted (3) - "hmm" heard as "home" or "2" (four), "let me think" as "let me
thanks" (three). A lower phrases' weight doesn't mend it (0.8: 87.6% found, 1.8% acted): it is the network's hearing, as
run RWE's was - the books have few fillers. If the full run hears them so, too: the fillers (tools/fillers.js), spoken
by the training's voices, in its 4-bit tuning.

More on top of the winners, 6 epochs each (10.65% without; the average 11.07%): 48 squeezed channels 10.49% (10.89%) -
within the noise, for 10% more weights; kernels of 15 10.95% (11.37%) - worse; 14 blocks 9.84% (10.11%) - 0.8 points for
25% more weights, what a bigger package would buy. None changes the full run.

The full run at epoch 22 of 40 (2026-12-22; the average, unquantized): people-dev's phone error 7.6% and word error
12.6% (15.9% released), and "hmm" isn't "home" any more (5 of 512 none acted) - but commands-dev falls to 84.1% found
(90.6% after the 6-epoch run, 88.6% released), 1.6% wrong. It is the short ones: one word 57% found (80% after 6 epochs,
81% released), two 77% (90%, 84%), five or more 95% (94%, 94%); every voice, with the average or without.

The first guess was the training speech, and it was wrong. It has nothing so short (of 52,669 clips none is one word,
and one is under a second - the fragments DESIGN.md describes, tools/speech.js --fragments, weren't asked for, in any
run recorded here), so 200 fragments of one to four words by each licensed voice (13,478 clips, 6.0 hours) joined it,
and epoch 22's network was tuned with them for 2 epochs: one-word commands still 57% found, all of them 84.7% (84.1%),
people-dev's word error the same 12.6%. It hears the generated voices' fragments better (one word's phone error 40% ->
30%), not the test voices'.

The cause is squeeze-and-excitation's average, over an utterance too short to say what the voice is. Commands-dev's
phone error, epoch 22's network, by the command's words:

| Heard | One | Two | Three | Four | Five or more |
| --- | --- | --- | --- | --- | --- |
| Alone | 66.5% | 46.4% | 33.4% | 28.3% | 26.4% |
| Joined, five commands of a voice in one utterance | 34.2% | 26.5% | 25.6% | 23.6% | 24.4% |
| Alone, with the average of its voice's joined commands | 40.1% | 27.9% | 25.7% | 23.8% | 26.1% |
| Alone, with 100 frames of people's average blended in | 55.6% | 41.4% | 35.3% | 30.9% | 28.1% |

Blending in a typical average isn't enough, so the training has to teach it.

It does. In training, a share of the utterances' averages are of a short stretch of them (0.3 to 2 seconds, anywhere) -
epoch 22's network tuned again as above (2 epochs, the fragments), unquantized:

| Averages of short stretches | people-dev word error | commands-dev found | Wrong | None acted | One word's phone error |
| --- | --- | --- | --- | --- | --- |
| None (the fragments alone) | 12.6% | 84.7% | 1.6% | 7 of 512 | 63.3% |
| Half, epoch 1 | 12.4% | 89.4% | 1.2% | 3 | 52.8% |
| Half, epoch 2 | 12.4% | 90.7% | 0.7% | 9 | |
| 80%, epoch 2 | 12.6% | 91.1% | 0.8% | 6 | 43.9% |

"hmm" heard as "home" comes and goes from epoch to epoch (three of the 9): the books have seven fillers but "oh" and
"ah", so the voices speak them, too - tools/fillers.js's, alone and before a fragment, 60 clips a voice (1.8 hours,
downloads/data/speech-fillers/).

The full run's end (40 epochs, the average, unquantized): people-dev's phone error 7.1%, word error 12.4% - and
commands-dev 72.0% found, 3.7% wrong: the longer it trained, the worse it heard short commands.

The front end has the same fault, in every network so far: each band's mean over the utterance is removed, and a
command's mean isn't its voice's. Commands-dev's phone error by the command's words, alone, with one average or both
taken from its voice's joined commands:

| Network | Averages | One | Two | Three | Four | Five or more |
| --- | --- | --- | --- | --- | --- | --- |
| The full run | Its own | 83.0% | 61.6% | 44.6% | 36.7% | 30.2% |
| | Both the voice's | 34.2% | 26.8% | 25.6% | 23.6% | 25.5% |
| Tuned with short stretches (80%) | Its own | 43.9% | 30.6% | 26.8% | 24.4% | 25.0% |
| | The bands' the voice's | 39.4% | 28.4% | 25.9% | 23.4% | 24.4% |
| | The blocks' the voice's | 41.5% | 28.6% | 26.0% | 24.1% | 26.2% |
| | Both the voice's | 35.0% | 26.2% | 25.0% | 23.0% | 24.9% |

With both, a command alone is heard as well as one joined to others (33.6% for one word) - the averages are all of it.
So the training's short stretches are of both (train.py --short-averages).

Epoch 22's network tuned for 2 epochs with both averages short (80%), unquantized: commands-dev 92.2% found (91.1% with
the blocks' alone), 0.7% wrong, 12 of 512 none acted (6); people-dev's word error 13.1% (12.6%) - its average was still
settling. The full run's network tuned for 6 epochs (final1 - 80%, the blocks' averages alone, the fragments and the
fillers), unquantized: 12.2%, and 90.4% found, 0.8% wrong, 5 none acted.
At 4 bits (3 epochs): people-dev's phone error 7.4% (7.0% unquantized), word error 12.6%, and 89.7% found, 0.7% wrong, 4
none acted - one more than the rule allows (three are "how much money do you have" heard "do i have", as the released
network hears it, and one "uh huh" heard "the home"). The decoder's settings, one at a time, don't mend it: a language
model weight of 1.0 finds 91.9% (word error 12.5%) but 8 none acted, 0.6 85.6% and 4; the blank penalty (0.5 to 2) and
the phrases' weight (0.9, 0.95) leave 4 or 5. It is the fallback, not the release.

The recipe's own run (full2 - the Makefile's: make speech train quantize): the fragments and the fillers (34.3 hours
generated, 134.9 in all), 40 epochs, half the utterances' averages short, both of them.

The new block in lib/model.js, profiled: SiLU is 3.5% of its time and squeeze-and-excitation under 1%, the pointwise
convolution three quarters. Two of its channels at a time (each frame's value read once for both), and four of the input
convolution's bands: 601 -> 374 ms for 12.5 seconds of speech (the released network 593), its log-probabilities within
0.0003 and its greedy phones the same.

Its result (2026-12-22): unquantized, people-dev's phone error 7.4%, word error 12.4%, and commands-dev 91.8% found,
0.6% wrong, 9 none acted. At 4 bits (3 epochs): 7.8%, 12.8%, and 91.4% found, 0.7% wrong, 7 none acted - more commands
than the fallback (89.7%), but the rule allows 3 none acted, so it isn't the release. The seven are five clips: one
"hmm" (Rishi - three cases) heard "home", two "yes" (Flo, Sandy) heard "cheers", two "how much money do you have" (Flo,
Shelley) heard "do i have". The decoder's settings don't mend it: the phrases' weight (0.3 to 0.9), the language model's
(0.7, 0.9), and the blank penalty (0 to 2), alone and the last two of the phrases' and the blank's together, leave 4 to
12 - the few with 4 or 5 find under 87.5%.

A likely cause for "yes": the short words people say alone. "Yes" alone is in 3 of the 70,268 training clips; "okay",
"yeah", and "hello" alone are in none. So the recipe's speech has replies now (tools/speech.js --replies - 36 of them,
72 clips a voice): 5,037 more training clips, 36.0 hours generated, 136.6 in all, the earlier clips unchanged.

Full2's network tuned at 4 bits for 6 epochs, not 3 - a longer tuning gains nothing, and the replies didn't mend "yes"
(both clips are of macOS's oldest engine, Eloquence):

| Tuning | Phone error | Word error | Commands found | Wrong | None acted |
| --- | --- | --- | --- | --- | --- |
| 3 epochs | 7.8% | 12.8% | 91.4% | 0.7% | 7 |
| 6 epochs | 7.9% | 12.8% | 91.0% | 0.9% | 11 |
| 6 epochs, the replies | 8.0% | 13.0% | 91.3% | 0.9% | 7 |

"Hmm" is the word file's fault: the voice says it with a vowel (the network hears HH AH M), and the word file has only
HH M, so "home" - a phrase of the site's - fits best. As HH AH M in the word file: 7 -> 4 none acted for the 3 epochs'
network (91.5% found), 7 -> 4 with the replies, 11 -> 8 for the 6 epochs', and the released network and the fallback as
they were (3 and 4). Not in the word file yet: "hum" has the same phones, so without a site's phrases "hmm" would be
written "hum".

Where 4 bits lose (full2's phone error, 7.4%, its weights rounded without tuning: 11.7%): the depthwise kernels, 2% of
the weights, cost as much as the pointwise, 80% of them - 8.8% with only them rounded, 9.1% with only the pointwise; the
input, output, and squeeze-and-excitation layers cost at most 0.1 each. So the depthwise kernels are float16 now
(model.py's convolutions, export.py) - 49 KB more, 1.25 MB, and lib/model.js reads it as it is.

(Superseded - the checkpoints are lost: "The Retraining", below.) Paused since 2026-12-22, 11:03, at the user's request
(nothing was running), each 1 epoch of 3 done (phone error 8.1%, both) - about 25 minutes left, the two together: full2's
network tuned at 4 bits for 3 epochs with the replies, its depthwise kernels float16 - kernels.sh kernels, and with the
weights averaged, kernels.sh kernels-average --average 0.9995 (downloads/train/full2/quantized-kernels,
quantized-kernels-average). The same commands resume them, and measure.

(Merged 2026-12-31.) Parked since 2026-12-24 on the branch network-block, not main: the network's new block and the training's short averages
(lib/model.js, train/, tools/speech.js, the Makefile, and their tests) - the training's gate passes, but the package's
doesn't until lib/models/ has a network with the new block, so the branch merges with the network that passes. Check it
out before resuming: the tunings have their own copy of the training's code, but measuring them reads the branch's
lib/model.js. The runs' checkpoints are in downloads/train/, the scratch scripts and results in downloads/net-scratch/
(they expect to be at the path in their S=).

The Retraining (2026-12-31): downloads/ was gone - most likely removed by a make superclean over all the projects on
2026-12-30 - and with it the data, every run's checkpoints (full2's and the two paused tunings'), and the scratch
scripts; there is no copy. It is the second time (run K's went the same way, 2026-12-21), so the training's runs are now
in runs/ (TRAIN_DIR), which no make target removes. What is left is the recipe, on network-block, and the results
above. So: the data made again, the recipe's run again (40 epochs, with the replies this time), its 4-bit tuning with
the depthwise kernels float16, and "hmm" in the word file as it is said (HH AH M) - another network than full2, so
measured from the start.

Started (2026-12-31): the data, on network-block with main merged. pg1342's pin no longer matched - Project Gutenberg
revised the text (and the Wayback Machine refuses this machine) - so it is pinned again: 51,927 sentences in all, as
before. The test set's commands were copied from voice-commands' cache, which was gone, too - tools/testset.js speaks them
itself now, the same way. Then make train and quantize (runs/run, runs/quantized), and runs/scratch/measure.sh - which
measures the released network first, on the same sets, for the bar.

The bar, measured again on the data made again (the released network): people-dev's word error 15.9%, commands-dev 88.6%
found, 0.5% wrong, 3 of 512 none acted - as it was, so the sets stand for the lost ones. With "hmm" as HH AH M in the word
file (a scratch copy), the released network's are the same: 15.9%, 88.5%, 0.5%, and 3 (all "how much money do you have").

Its result (2026-12-31, 40 epochs in 5 hours 35 minutes, and 3 epochs at 4 bits - the network 1.25 MB):

| Network | People-dev's phone error | Word error | Commands found | Wrong | None acted |
| --- | --- | --- | --- | --- | --- |
| Unquantized (the average) | 7.7% | 12.6% | 91.5% | 0.9% | 8 of 512 |
| 4 bits | 7.9% | 12.8% | 92.4% | 0.6% | 9 |
| 4 bits, "hmm" as HH AH M | 7.9% | 12.8% | 92.2% | 0.6% | 6 |

The most commands found of any network, and none acted over the rule's 3. The six: "how much money do you have" heard "do
i have" (three, as the released network hears it), and three the released network doesn't act on - "the oven settings are
wrong" heard "see the settings", "the settings on my phone are confusing" "edit my settings", and "I'm going to the
store" "go to the start". Those are speech bent to a phrase, so the decoder's settings were swept on the same outputs
(runs/scratch/sweep.sh and sweep2.sh - 144 combinations of the phrases' weight, the language model's, and the blank
penalty). This network's commands have room that full2's hadn't: a language model weight of 0.7 or 0.75 finds over 90%
with 3 or fewer none acted, over a broad range. With make words' own word file ("hmm" as HH AH M - tools/fillers.js's
FILLER_PHONES), 4 bits, the nearest candidates:

| Phrases' weight | lm weight | Blank penalty | Word error | Commands found | Wrong | None acted |
| --- | --- | --- | --- | --- | --- | --- |
| 0.93 | 0.8 | 1 (the released defaults) | 12.8% | 92.2% | 0.6% | 6 of 512 |
| 0.93 | 0.75 | 1.5 | 13.0% | 91.8% | 0.6% | 3 |
| 0.9 | 0.75 | 1.5 | 13.0% | 91.3% | 0.6% | 3 |
| 0.9 | 0.7 | 1 | 13.0% | 90.6% | 0.5% | 3 |
| 0.85 | 0.7 | 1 | 13.0% | 89.7% | 0.4% | 2 |

Chosen before the test sets were heard: 0.93 (as it was), 0.75, and 1.5 - the most found with 3 none acted (the three
"do i have"); its neighbors have 3 or 4. So it passes, just: 3 is the rule's most, and it was chosen from many on those 512
cases. People reading books never act, with any of them (people-dev's 2,703 utterances with the bank's phrases
expected). "Hmm" with its vowel doesn't cost the voices that say it without one: of the training voices' 219, 199 are
heard as a filler (198 before). voice-commands' validator doesn't choose - its quick voices and the bank's phrases are
test-commands.

The test sets, once (2026-12-31) - the released package (1.1.1) and the new one, each with its own model and decoder's
defaults, on the same clips (test-commands is spoken again, so 1.1.1's are not its numbers before - 91.7% found, 0.4%
wrong, 1.2% acted, 81.7% without the lead-in):

| | 1.1.1 | The new network |
| --- | --- | --- |
| test-human, word error | 16.2% | 13.4% |
| test-commands with the lead-in, found (wrong, none acted) | 92.9% (0.5%, 4 of 512) | 94.9% (0.4%, 2 of 512) |
| test-commands without it | 85.8% (0.5%, 5) | 74.2% (1.0%, 6) |

It is kept: better at all the package is for - and worse without the sound before the speech, which a voice detector's
utterance has and another's audio may not.

Mended the same day: the network needs only a moment of quiet before the speech, so the package hears 0.1 s of silence
before every utterance (lib/features.js's SILENCE - tools/hear.js, too). On commands-dev, found (none acted), and
people-dev's word error:

| Silence added | Speech at the first sample | With the lead-in | People-dev |
| --- | --- | --- | --- |
| None | 70.7% (3 of 512) | 91.8% (3) | 13.0% |
| 0.1 s | 91.8% (3) | 91.9% (3) | 13.0% |
| 0.2 s | 91.3% (3) | 91.6% (4) | 12.9% |
| 0.3 s | 91.2% (3) | 91.8% (4) | 12.9% |

(1.1.1 finds 80.0% at the first sample.) Only the sound before matters - 0.5 s after it alone finds 71.8%. In silence,
noise, or a click the new network hears nothing, with it or without; 1.1.1 hears "it" in noise.

The test sets again, as the package ships (with the silence; chosen on commands-dev, above): test-human 13.3%,
test-commands 94.8% found, 0.4% wrong, 2 of 512 none acted ("can you hear me" and "how much money do you have"), and
93.6% found without the lead-in (1.1.1 85.8%). Better than 1.1.1 on all of them.

The sites' dev cases (voice-commands' validator, its 8 quick voices, in scratch copies of it - correct, and none acted),
1.1.1 and the new package on the same speech:

| Site | 1.1.1 | The new package |
| --- | --- | --- |
| The bank | 92.8%, 3 of 512 | 94.7%, 2 |
| adventure | 85.7%, 5 of 656 (fails - the bar is 90%) | 90.3%, 4 (passes) |
| ollama-chat | 91.4%, 0 of 784 | 92.7%, 2 ("i need to go home", and "that model is huge" heard "model 2") |

The validator can't start with an empty speech cache: its workers speak a phrase two cases share to one temporary file,
and a say that hangs is never stopped (tools/testset.js's have a timeout) - mended in the scratch copies, and
since in voice-commands 1.2.0.

Two seconds of speech take 68 ms (1.1.1 87 ms), and the model 69 MB of memory (64 MB). Its small dense layers as plain
loops: 3% less for a short command. Tried, and not kept: the depthwise convolution three taps at a time (1.4% to 2.1%,
for a second path).

So the rule is met (people-dev's word error under 15.9%, commands-dev at least 88.6% found, at most 3 none acted), and it
is 1.2.0's network - network-block merged into main (2026-12-31), the release prepared; publishing it is the user's.
PicoVox stays pinned at 2.0.13 (2.0.15 is out): the labels and the word file are its, and 2.0.15 would change 6 of the
corpus's 51,927 sentences (kings' numerals) and no word's phones. voice-commands and the sites have moved to it since
(Where It Stands, above).

Not started: a larger teacher, people at their own microphones, and more than 2 MB - in Next, above.


## Everyday Speech (Done)

2027-01-01, on the branch general-speech, merged into main the same day - part of 1.2.0 (the user's decision: 1.2.0, prepared
on main and not published, waited for it; its changelog section was made again). 1.2.0 is published (2027-01-01), npm's files
the same as main's at a69b761. General speech was measured by books alone, and a person dictates messages. In order: a
measure of it, today's words and language model, the decoder, and the network only if the hearing is what's left. The model
stays about 2.2 MB.

The measure: 408 everyday sentences (train/data/everyday.json - written by Claude, to measure and never to train), every
other one everyday-dev's (which chooses) and the others everyday's (measured once), each set in natural voices of its own -
macOS's, and the four Phonon and Kokoro voices held out of the training (tools/testset.js). macOS's robotic voices (Eddy,
Flo, and the other Eloquence ones) were tried first and aren't a person's measure: 38% to 52% word error, where the
natural ones are 18% to 33%.

Where 1.2.0 is on everyday-dev: word error 26.2% (people-dev 13.0%), phone error 13.9% (7.9%), and 3.6% of its words
aren't in the list ("email", "weekend", "photos", "app"). With those added (an oracle), 23.9%; with perfect phones, 10.6%,
and 3.7% with both. So the words and the language model are worth a lot, and the hearing more.

The text is a local model's, as decided (Qwen 4 35B, Apache 2.0, through Ollama - tools/everyday.js: 1,752 requests of 60
sentences). tools/words.js mixes it with the books as a source of its own, by a share (--everyday, --share); without it,
the word file is 1.2.0's, byte for byte. The first eighth of it (189,000 words), 1.2.0's network and decoder:

| Everyday sentences' share | everyday-dev | people-dev | commands-dev found (none acted) |
| --- | --- | --- | --- |
| None (1.2.0) | 26.2% | 13.0% | 91.9% (3 of 512) |
| 0.05 | 17.9% | 13.0% | 92.1% (6) |
| 0.15 | 15.7% | 13.2% | 92.1% (6) |
| 0.3 | 15.1% | 13.5% | 91.9% (6) |
| 0.5 | 14.4% | 13.8% | 92.0% (6) |
| 0.7 | 13.7% | 14.1% | 92.1% (6) |

One language model wrote the text and another the sentences, so this may flatter it. Two checks, each 200 sentences that
people wrote (chosen by their hash, to measure only, in everyday-dev's voices): Tatoeba's (CC BY 2.0), and the small files
volunteers gave Common Voice (CC0). They say the gain is real, and a sixth to a third of what everyday-dev says. They also say
people's own sentences are worth adding: Tatoeba's CC0 ones (348,000 words, its stock names' sentences left out) help on
Common Voice's sentences too, which they have nothing to do with. The first quarter of the text (325,000 words):

| Text (share 0.3, language model weight 0.75) | everyday-dev | Tatoeba's | Common Voice's | people-dev |
| --- | --- | --- | --- | --- |
| None (1.2.0) | 26.2% | 17.2% | 26.2% | 13.0% |
| The local model's | 13.8% | 15.8% | 23.6% | 13.5% |
| Tatoeba's CC0 | 19.8% | 15.5% | 24.0% | 14.0% |
| Both | 14.5% | 15.2% | 22.3% | 13.5% |

The false acts that doubled (3 to 6) were all "hmm", heard as "home": the text has the word, and its phones for it were
used in place of the fillers' own. A filler now has its own whatever the text's are, and it is 3 again.

The books' loss is won back by the language model's weight - a better model deserves more of it: at 0.85 (with both, and a
share of 0.15), everyday-dev 14.9%, Tatoeba's 14.8%, people-dev 12.9%, and commands-dev 93.0% found, 0.6% wrong, 3 acted.
At 0.95 every word error falls again, but 5 or 6 are acted on (at 0.9, 4). A beam of 128 is worth 0.1 to 0.2 points (its time not measured).

Common Voice's collected sentences (CC0, 502,000 words) with those help a little more, and keep the books at 13.0% at a
share of 0.3: everyday-dev 13.7%, Tatoeba's 14.6%, and commands-dev 93.0% found, 3 acted. So the everyday text is three
sources: the local model's, Tatoeba's (train/data/tatoeba.txt - its export is replaced weekly, so the text is here), and
Common Voice's (downloaded at a commit). Common Voice's other files make two new sets, contributed-dev and contributed
(train/data/contributed.json, 200 sentences each - a measure no language model wrote): 1.2.0 is 25.4% on contributed-dev,
and this 20.8%. The local model's text is still helping at 482,000 words (a quarter, a half, and all of it: everyday-dev
14.7%, 14.0%, 13.2%), so all of it was written.

All of it (1,752 requests in about seven hours; 2.25 million words with people's, 197,550 sentences, and none of the test
sets') is in runs/everyday-text/ (EVERYDAY_DIR), not downloads/data/: make superclean would remove what can't be written the same
again. On 1.2.0's network, language model weight 0.85:

| Share | everyday-dev | contributed-dev | Tatoeba's | people-dev | commands-dev found / wrong (none acted) |
| --- | --- | --- | --- | --- | --- |
| 0.2 | 13.5% | 21.2% | 14.6% | 12.9% | 93.0% / 0.6% (3) |
| 0.25 | 12.9% | 21.0% | 14.4% | 13.0% | 93.0% / 0.6% (3) |
| 0.3 | 12.4% | 20.7% | 14.3% | 13.1% | 93.0% / 0.6% (3) |
| 0.35 | 12.1% | 20.6% | 14.3% | 13.2% | 93.0% / 0.6% (3) |
| 0.4 | 11.5% | 20.4% | 14.4% | 13.3% | 93.0% / 0.6% (3) |

By the rule (the books at most 13.0%) the share is 0.25 on this network; on the fine-tuned one (below), 0.35.

The word file's size is spent as well as it can be: at 30,000 words and 140,000 pairs the books are 13.6%, and at 50,000
and 100,000 the file is 1.13 MB for the same errors. It stays 40,000 and 120,000.

The hearing, by voice: on books and then on everyday sentences, am_michael's phone error is 3.4% and 5.3%, and Bryony's 10.0%
and 13.7% (both held out of the training) - so everyday wording is heard about one and a half times as badly, which everyday
clips in the training speech might mend (make speech's --everyday: 14,600 clips, 16.0 hours; a fine-tuning from runs/run
first, not a new run - runs/everyday, started 2027-01-01 08:58: 10 epochs at a rate of 0.002, its weights averaged). The
Indian English voices are 15.5% and 21.0% - an accent the training lacks, which needs people's speech in more accents
(another version's).

The fine-tuning (runs/everyday: 10 epochs, two hours) and its 4-bit tuning (runs/everyday-quantized, 40 minutes), heard by the
package: kept - better than the words alone, at the same books and size. Phone error val-voice 5.5% -> 5.1%, people-dev
7.7% -> 7.5% (7.9% -> 7.7% at 4 bits). With it, the decoder's settings chosen again: the language model's weight 0.95, a blank
costs 1.75, the phrases' weight 0.88, and the share 0.35.

| | everyday-dev | contributed-dev | people-dev | commands-dev found / wrong (none acted) |
| --- | --- | --- | --- | --- |
| 1.2.0 before this | 26.2% | 25.4% | 13.0% | 91.9% / 0.6% (3 of 512) |
| The words (share 0.25, weight 0.85) | 12.9% | 21.0% | 13.0% | 93.0% / 0.6% (3) |
| And the network (share 0.35) | 11.3% | 20.2% | 13.0% | 92.3% / 0.3% (3) |
| And its settings (0.95, 1.75, 0.93) | 10.8% | 19.7% | 13.0% | 93.3% / 0.5% (2) |
| The same, the phrases' weight 0.88 - what ships | 10.8% | 19.7% | 13.0% | 92.6% / 0.3% (2) |

The phrases' weight is adventure's doing. With the new network it acted on 7 of its 656 none cases (its bar is 6; 1.2.0 acted
on 4), at both settings of the language model's weight and the blank: "uh huh" heard as "enter", "wow" as "nap", "oops" as
"up". At 0.91 and 0.9 it is 6, and at 0.88 5. So the noises people make are what the network is worse at now: next time, more
of them in the training speech than tools/fillers.js's few. A blank costing 1 is better on every sentence, and acts on 5 or 6
of commands-dev's.

The sites' dev cases, by voice-commands' validator, with the package as it ships - all three pass: bank 95% found (2 of 512
none cases acted), adventure 91% (5 of 656), ollama-chat 93% (2 of 784).

The test sets, heard once, after everything was chosen (1.2.0 before this, on the same clips, beside them):

| | Before | As it ships |
| --- | --- | --- |
| everyday (204 sentences, 8 voices) | 24.0% | 8.2% |
| contributed (200 sentences people wrote, 8 voices) | 26.4% | 18.9% |
| human (test-clean) | 13.3% | 13.4% |
| commands, with the lead-in - found / wrong (none acted) | 94.8% / 0.4% (2 of 512) | 95.4% / 0.3% (2) |
| commands, at the first sample | 93.6% / 0.6% (2) | 94.8% / 0.2% (2) |

So general speech is better by a quarter on sentences people wrote, and by two thirds on everyday ones (a language model's,
as much of the text is, so that flatters it); the books are the same (0.1 points worse). Not measured: people speaking
naturally - these voices are synthetic, and test-clean's people read. Nor does the training have any, or the accents it hears
worst (Indian English) - in Next, above.

The local model's memory grew past 100 GB (it keeps every request's state): its requests have a small context now, and it
is unloaded every 200.


## Before: People's Speech

Runs R (run A's network, people only) and RW (512 channels, people and the generated speech) - restarted from scratch
after a pause (they had reached people 21.5% at epoch 8 and 22.7% at epoch 3). Training now resumes: each epoch saves
last.pt (the model, optimizer, schedule, best, random generators), and --resume goes on from it.

Then: tune the decoder on people-dev, the word error rate on test-human, the commands (tools/commands.js); the page
context's phrases, every number, and a compact words file.

The word file (lib/words.js, tools/words.js): binary - varint word indexes, one-byte log-probabilities (tenths of a
nat). 4.4 MB of JSON (1.0 MB brotli) is now 0.90 MB (0.49 MB brotli, 0.55 MB gzip), word error unchanged (W: val-voice
25.7%, people 53.9%). Pruning pairs seen once (--min-count=2): 0.53 MB (0.26 MB brotli), but val-voice 26.7%, people
54.6%; seen fewer than three times: 0.47 MB, 27.1%, 54.9%. Not pruned, for now.

## The Pilot (Done)

The first question: can a small network trained only on synthetic voices hear the phones of voices it has never heard?
No - see runs A to M.

1. Speech - about 20 hours: Phonon's 37 voices (2 held out) and PicoVox's 12 voices in its styles
2. Ears - a 0.5M-parameter phone network (A: log-mel and time convolutions)
3. Then, each kept only if it measures better: the code front end (B), a frequency convolution (C), PicoVox's exact frame
   labels (D), articulatory features (E)
4. Words - the word list, the language model, and the decoder: the word error rate
5. Commands - voice-commands' regular expressions on the text: the bank's dev set


## Decisions

- 2026-12-18 - General speech to text, not command scoring against the audio (the user's decision); training on
  synthetic speech only - Phonon and PicoVox; PyTorch and numpy for the training (train/, its own environment)
- 2026-12-18 - Whole utterances, not streaming: the network is about 0.5M multiply-adds per 20 ms frame (5 s of speech
  in about 50 ms of JavaScript), so the per-utterance band means and look-ahead convolutions are free
- 2026-12-18 - The language model's text is written by a local LLM (everyday modern sentences - generated, like the
  speech; never a cloud model); the decoder takes an optional list of expected phrases (a site's commands) and favors
  them
- 2026-12-18 - Numbers come out as digits - "transfer 100 dollars" (the user's decision): the decoder's spoken words,
  then their written form (lib/numbers.js - PicoVox's numberWords inverted)
- 2026-12-18 - People to measure by: LibriSpeech's test-clean (CC BY 4.0, pinned by SHA-256, measurement only - never
  trained on); its text is in the training corpus once ("what was that")
- 2026-12-18 - The network trains on people's speech, not only generated speech (the user's decision, after runs A to
  M: synthetic voices are islands - the training's synthesizers taught it those synthesizers, not people): LibriSpeech's
  train-clean-100 (251 people, 100 h, CC BY 4.0); dev-clean chooses the best epoch and tunes the decoder; generated
  speech stays for what people's recordings lack (short commands, a site's words)
- 2026-12-18 - The language model's text adds LibriSpeech's language model text (public domain books, every 40th line -
  20.7M words), the word file kept at its size by pruning (40K words, 120K pairs): word error 25.4% -> 20.8% (people-dev).
  A local LLM's everyday modern sentences (the decision above) are still to come - for the words books lack
- 2026-12-18 - The network is deeper, not wider: 11 blocks of 384 channels, not 6 of 512 - the same size and speed,
  phone error people-dev 13.0% -> 11.2%, test-human word error 20.9% -> 19.1% (4 bits)
- 2026-12-19 - The build is javascript-build's (Responsible Maintenance): make commit is the gate - the tests, lint
  (lib/, test/, and tools/), the documentation, and 100% coverage. Its make clean removes build/, so the data moved to
  downloads/data/ (DATA_DIR - hours of speech; make superclean removes it)
- 2026-12-19 - The training (train/) is a python-build package: unit tests (CPU, tiny clips and network - under a
  second), pylint, and 100% branch coverage, in make commit's gate. Its modules' outputs are unchanged (the training,
  resumed and quantized, the export, the outputs, and the evaluation - byte-identical on the tests' data)
- 2026-12-21 - The training's runs are in downloads/train/ (TRAIN_DIR), not build/train/: make clean - which preparing a
  release runs - removed build/, and with it run K's checkpoints (about 2.3 hours of training, not the same bit for bit
  when made again). The runs so far moved there (downloads/train/, and run P's - downloads/train-P/)
- 2026-12-21 - The decoder recombines (of the hypotheses with the same last word at the same node, the best only) and a
  blank costs 1 (decode's blankPenalty); the language model's weight is 0.8 (0.7), the phrases' weight still 0.97 -
  chosen on people-dev and commands-dev: people's word error 17.8% -> 15.9% (test-human 18.2% -> 16.2%), the commands
  found 79.3% -> 86.1% (test-commands 87.4% -> 91.7%), the same size and speed

- 2026-12-31 - The training's runs are in runs/ (TRAIN_DIR), not downloads/train/: make superclean - which a clean of all
  the projects runs - removed them. No make target removes runs/
- 2026-12-31 - The network has squeeze-and-excitation, SiLU, and kernels of 9, its depthwise weights float16 (1.25 MB,
  1.05 before); the language model's weight is 0.75 (0.8) and a blank costs 1.5 (1), the phrases' weight still 0.93 -
  chosen on people-dev and commands-dev; "hmm" is HH AH M in the word file; and the package hears 0.1 s of silence before
  an utterance: test-human's word error 16.2% -> 13.3%, test-commands 92.9% -> 94.8% found, none acted 4 -> 2 of 512

- 2027-01-01 - The word file's text has everyday sentences (35% of the model - a local model's, and people's, CC0), and the
  network is tuned on everyday clips (make tune); the language model's weight is 0.95 (0.75), a blank costs 1.75 (1.5), and
  the phrases' weight is 0.88 (0.93) - chosen on the dev sets and the sites: everyday speech's word error 24.0% -> 8.2%, and
  26.4% -> 18.9% on sentences people wrote, test-human 13.3% -> 13.4%, test-commands 94.8% -> 95.4% found. The everyday
  sentences are in runs/everyday-text/ (EVERYDAY_DIR), which no make target removes - they can't be made the same again

- 2027-01-02 - General speech comes first in what is next (the user's priority) - before background sounds, and before the
  commands

- 2026-12-21 - PicoVox is pinned exactly (2.0.13): its G2P makes the training's labels and the word file's phones, so
  another version of it is another model's data. The transcribe tests say "Go back to the start." - run K's network
  hears 2.0.13's new voice saying "Go back." as "the back"


## Dead Ends

Each measured and not kept (above):

- Synthetic speech alone (runs A to WM) - the network learns its synthesizers, not people
- The frames' first cepstra, and dropout (runs B and D) - within half a point
- Deeper still, 16 blocks of 320 channels (run RWE) - "hmm" heard as a command
- The page context's phrases only; the phrases' model with each pair once, or with joins
- Pruning the word file's pairs by count - the weighted difference keeps more at a size
