// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The words: a word list, each word's phones, and a word language model - from text in spoken form (tools/corpus.js's
// sentences: lowercase words, each word's phones as PicoVox's front end says them). The held-out sentences (tools/speech.js's
// "val") are left out.
//
//     node tools/words.js <sentences.jsonl> <words.bin> [<phrases.jsonl>...] [--min-count=1]
//
// A site's expected phrases (tools/phrases.js) add their words to the word list (after the corpus's, with their phones),
// not to the language model - the decoder favors the phrases themselves (lib/decoder.js's expect).
//
// The language model is an interpolated Kneser-Ney bigram (discount 0.75): a seen pair's probability is its discounted
// count plus a share of the word's "continuation" probability (how many words it follows); an unseen pair's is that
// share alone. Pairs seen fewer than --min-count times are left out (pruned), and their context's backoff renormalized:
// the probability left over by the kept pairs, over the continuation probability of the words not kept. The word file
// is lib/words.js's.

import {readFileSync, writeFileSync} from 'node:fs';
import {encodeWords} from '../lib/words.js';
import process from 'node:process';

const DISCOUNT = 0.75;


// Main
const args = process.argv.slice(2);
const [sentencesPath, outPath, ...phrasesPaths] = args.filter((arg) => !arg.startsWith('--'));
const minCount = Number(args.find((arg) => arg.startsWith('--min-count='))?.slice(12) ?? 1);
const sentences = readFileSync(sentencesPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
    .filter((sentence) => parseInt(sentence.id.slice(0, 4), 16) % 50 !== 0);

// Each word's count and its most common phones
const counts = new Map();
const pronunciations = new Map();
for (const sentence of sentences) {
    const words = sentence.text.split(' ');
    const phones = sentence.phones.split(' | ');
    for (const [ix, word] of words.entries()) {
        counts.set(word, (counts.get(word) ?? 0) + 1);
        const forms = pronunciations.get(word) ?? new Map();
        forms.set(phones[ix], (forms.get(phones[ix]) ?? 0) + 1);
        pronunciations.set(word, forms);
    }
}
const words = [...counts.keys()].sort((first, second) => counts.get(second) - counts.get(first) || (first < second ? -1 : 1));
const phones = words.map((word) => [...pronunciations.get(word).entries()].sort((first, second) => second[1] - first[1])[0][0]);

// The phrases' words not in the corpus
for (const phrasesPath of phrasesPaths) {
    for (const line of readFileSync(phrasesPath, 'utf8').trim().split('\n')) {
        const phrase = JSON.parse(line);
        const groups = phrase.phones.split(' | ');
        for (const [ix, word] of phrase.text.split(' ').entries()) {
            if (!counts.has(word)) {
                counts.set(word, 0);
                words.push(word);
                phones.push(groups[ix]);
            }
        }
    }
}
const index = new Map(words.map((word, ix) => [word, ix]));

// The bigram counts
const boundary = words.length;
const pairs = new Map();
for (const sentence of sentences) {
    const ids = [boundary, ...sentence.text.split(' ').map((word) => index.get(word)), boundary];
    for (let ix = 1; ix < ids.length; ix += 1) {
        const following = pairs.get(ids[ix - 1]) ?? new Map();
        following.set(ids[ix], (following.get(ids[ix]) ?? 0) + 1);
        pairs.set(ids[ix - 1], following);
    }
}

// Continuation probabilities: the share of distinct pairs each word ends
const continuations = new Map();
let pairTotal = 0;
for (const following of pairs.values()) {
    for (const word of following.keys()) {
        continuations.set(word, (continuations.get(word) ?? 0) + 1);
        pairTotal += 1;
    }
}
const unigram = (word) => (continuations.get(word) ?? 0.5) / pairTotal;

// Each context's kept pairs' interpolated probabilities, and its backoff weight
const backoffs = {};
const bigrams = {};
for (const [context, following] of pairs.entries()) {
    const total = [...following.values()].reduce((sum, count) => sum + count, 0);
    const backoff = DISCOUNT * following.size / total;
    const kept = [...following.entries()].filter(([, count]) => count >= minCount)
        .map(([word, count]) => [word, (count - DISCOUNT) / total + backoff * unigram(word)]);
    if (kept.length > 0) {
        const keptProbability = kept.reduce((sum, [, probability]) => sum + probability, 0);
        const keptUnigram = kept.reduce((sum, [word]) => sum + unigram(word), 0);
        backoffs[context] = Math.log((1 - keptProbability) / (1 - keptUnigram));
        bigrams[context] = kept.map(([word, probability]) => [word, Math.log(probability)]);
    }
}
const bytes = encodeWords({
    words,
    phones,
    'unigrams': Array.from({'length': boundary + 1}, (_, word) => Math.log(unigram(word))),
    backoffs,
    bigrams
});
writeFileSync(outPath, bytes);
const pairCount = Object.values(bigrams).reduce((sum, list) => sum + list.length, 0);
const added = words.filter((word) => counts.get(word) === 0).length;
console.log(`${outPath}: ${(bytes.length / 1e6).toFixed(2)} MB - ${words.length} words (${added} from the phrases), ${pairCount} pairs ` +
    `(seen at least ${minCount} times), from ${sentences.length} sentences`);
