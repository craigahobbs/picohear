// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The words: a word list, each word's phones, and a word language model - from text in spoken form (tools/corpus.js's
// sentences: lowercase words, each word's phones as PicoVox's front end says them). The held-out sentences (tools/speech.js's
// "val") are left out.
//
//     node tools/words.js <sentences.jsonl> <words.json> [<phrases.jsonl>...]
//
// A site's expected phrases (tools/phrases.js) add their words to the word list (after the corpus's, with their phones),
// not to the language model - the decoder favors the phrases themselves (lib/decoder.js's expect).
//
// The language model is an interpolated Kneser-Ney bigram (discount 0.75): a seen pair's probability is its discounted
// count plus a share of the word's "continuation" probability (how many words it follows); an unseen pair's is that
// share alone. words.json is {"words", "phones" (each word's), "unigrams", "backoffs", "bigrams" (each word's following
// [word index, log-probability] pairs)} - word index words.length is the sentence's start (as a context) and end (as a
// word); log-probabilities are natural.

import {readFileSync, writeFileSync} from 'node:fs';
import process from 'node:process';

const DISCOUNT = 0.75;


// Main
const [sentencesPath, outPath, ...phrasesPaths] = process.argv.slice(2);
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

// Each context's backoff weight and its seen pairs' interpolated probabilities
const backoffs = {};
const bigrams = {};
for (const [context, following] of pairs.entries()) {
    const total = [...following.values()].reduce((sum, count) => sum + count, 0);
    const backoff = DISCOUNT * following.size / total;
    backoffs[context] = Math.log(backoff);
    bigrams[context] = [...following.entries()].map(([word, count]) => [word, Math.log((count - DISCOUNT) / total + backoff * unigram(word))]);
}
const round = (value) => Number(value.toFixed(4));
writeFileSync(outPath, JSON.stringify({
    words,
    phones,
    'unigrams': Array.from({'length': boundary + 1}, (_, word) => round(Math.log(unigram(word)))),
    'backoffs': Object.fromEntries(Object.entries(backoffs).map(([context, value]) => [context, round(value)])),
    'bigrams': Object.fromEntries(Object.entries(bigrams).map(([context, list]) => [context, list.map(([word, value]) => [word, round(value)])]))
}));
const pairCount = Object.values(bigrams).reduce((sum, list) => sum + list.length, 0);
const added = words.filter((word) => counts.get(word) === 0).length;
console.log(`${outPath}: ${words.length} words (${added} from the phrases), ${pairCount} pairs, from ${sentences.length} sentences`);
