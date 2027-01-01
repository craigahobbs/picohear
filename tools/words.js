// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The words: a word list, each word's phones, and a word language model - from text in spoken form: tools/corpus.js's
// sentences (lowercase words, each word's phones as PicoVox's front end says them - the held-out sentences,
// tools/speech.js's "val", left out), and every 40th line of LibriSpeech's language model text (tools/librispeech.js's
// lmText - 20 million words of books); and, mixed with them, today's: tools/everyday.js's sentences.
//
//     node tools/words.js <sentences.jsonl> <words.bin> [--everyday=<sentences.jsonl>] [--share=<share>] [--every=40]
//         [--vocabulary=40000] [--pairs=120000]
//
// The books and the everyday sentences are two sources, each with its own counts, and the everyday sentences' share of the
// model is --share (a twentieth of the books' size, they'd be lost in one count): a word's or a pair's frequency is its
// frequency in each source, by the sources' shares.
//
// The word list is the text's most common words, each with the sentences' most common phones for it - or, for a word the
// corpus lacks, PicoVox's G2P of the word alone (a word it says as other words is left out). A site's expected phrases
// (PicoHear.expect's phrase model) add their words when the site loads (lib/words.js's addWords). The filler sounds
// (tools/fillers.js) the text lacks are added here, and each that has its own phones there has them whatever the text's are.
//
// The language model is an interpolated Kneser-Ney bigram (discount 0.75) of each source: a seen pair's probability is its
// discounted count plus a share of the word's "continuation" probability (how many words it follows); an unseen pair's is
// that share alone. After a word, the sources count by how often each has the word. Pairs with a word not in the list are
// not counted. The pairs that most change the model are kept (their weighted difference: the count times the log of the
// pair's probability over its backoff estimate), and each context's backoff renormalized: the probability left over by the
// kept pairs, over the continuation probability of the words not kept. The word file is lib/words.js's.

import {FILLERS, FILLER_PHONES} from './fillers.js';
import {addWords, encodeWords} from '../lib/words.js';
import {createReadStream, readFileSync, writeFileSync} from 'node:fs';
import {label, lmText} from './librispeech.js';
import {createGunzip} from 'node:zlib';
import {createInterface} from 'node:readline';
import process from 'node:process';

const DISCOUNT = 0.75;

// The everyday sentences' share of the model
const SHARE = 0.35;


// Main - downloadText gets the language model text (its path)
export async function main(args, downloadText = lmText) {
    const option = (name, fallback) => Number(args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback);
    const [sentencesPath, outPath] = args.filter((arg) => !arg.startsWith('--'));
    const every = option('every', 40);
    const vocabulary = option('vocabulary', 40000);
    const keepPairs = option('pairs', 120000);
    const everydayPath = args.find((arg) => arg.startsWith('--everyday='))?.slice(11);
    const share = everydayPath === undefined ? 0 : option('share', SHARE);

    // The corpus's and the everyday sentences (the held-out ones left out), and each word's labels
    const readSentences = (path) => readFileSync(path, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
        .filter((sentence) => parseInt(sentence.id.slice(0, 4), 16) % 50 !== 0)
        .map((sentence) => ({'words': sentence.text.split(' '), 'phones': sentence.phones.split(' | ')}));
    const sentences = readSentences(sentencesPath);
    const everyday = share === 0 ? [] : readSentences(everydayPath);
    const pronunciations = new Map();
    for (const sentence of [...sentences, ...everyday]) {
        for (const [ix, word] of sentence.words.entries()) {
            const forms = pronunciations.get(word) ?? new Map();
            forms.set(sentence.phones[ix], (forms.get(sentence.phones[ix]) ?? 0) + 1);
            pronunciations.set(word, forms);
        }
    }

    // Each sentence's words, and its source (0 - the books: the corpus's, then the language model text's every k-th line -
    // its first line is empty - read again on each call; 1 - the everyday sentences)
    const textPath = await downloadText();
    async function eachSentence(callback) {
        for (const sentence of sentences) {
            callback(sentence.words, 0);
        }
        for (const sentence of everyday) {
            callback(sentence.words, 1);
        }
        let lineNumber = 0;
        for await (const line of createInterface({'input': createReadStream(textPath).pipe(createGunzip())})) {
            if (lineNumber % every === 0 && line !== '') {
                callback(line.toLowerCase().split(' '), 0);
            }
            lineNumber += 1;
        }
    }

    // The word list: the most common words, each labeled
    const sources = (share === 0 ? [1] : [1 - share, share]).map((part) => ({
        part, 'counts': new Map(), 'wordCount': 0, 'pairs': new Map(), 'continuations': new Map(), 'pairTotal': 0
    }));
    let sentenceCount = 0;
    await eachSentence((words, source) => {
        sentenceCount += 1;
        sources[source].wordCount += words.length;
        const {counts} = sources[source];
        for (const word of words) {
            counts.set(word, (counts.get(word) ?? 0) + 1);
        }
    });
    const words = [];
    const phones = [];
    const frequencies = new Map();
    for (const {part, counts, wordCount} of sources) {
        for (const [word, count] of counts) {
            frequencies.set(word, (frequencies.get(word) ?? 0) + part * count / wordCount);
        }
    }
    const byFrequency = (first, second) => frequencies.get(second) - frequencies.get(first) || (first < second ? -1 : 1);
    for (const word of [...frequencies.keys()].sort(byFrequency)) {
        if (words.length === vocabulary) {
            break;
        }
        const forms = pronunciations.get(word);
        const commonest = forms && [...forms.entries()].sort((first, second) => second[1] - first[1])[0][0];
        const said = FILLER_PHONES[word] ?? commonest;
        const labeled = said ? {'text': word, 'phones': said} : label(word);
        if (labeled.text === word) {
            words.push(word);
            phones.push(labeled.phones);
        }
    }
    const index = new Map(words.map((word, ix) => [word, ix]));

    // The bigram counts
    const boundary = words.length;
    await eachSentence((sentenceWords, source) => {
        const {pairs} = sources[source];
        const ids = [boundary, ...sentenceWords.map((word) => index.get(word)), boundary];
        for (let ix = 1; ix < ids.length; ix += 1) {
            if (ids[ix - 1] !== undefined && ids[ix] !== undefined) {
                const following = pairs.get(ids[ix - 1]) ?? new Map();
                following.set(ids[ix], (following.get(ids[ix]) ?? 0) + 1);
                pairs.set(ids[ix - 1], following);
            }
        }
    });

    // Continuation probabilities: the share of distinct pairs each word ends
    for (const source of sources) {
        for (const following of source.pairs.values()) {
            for (const word of following.keys()) {
                source.continuations.set(word, (source.continuations.get(word) ?? 0) + 1);
                source.pairTotal += 1;
            }
        }
    }
    // (a word only ever after words not in the list ends none - half a pair)
    const unigrams = Array.from({'length': boundary + 1}, (_unused, word) => sources.reduce(
        (sum, {part, continuations, pairTotal}) => sum + part * (continuations.get(word) ?? 0.5) / pairTotal, 0
    ));

    // Each context's pairs' interpolated probabilities and weighted differences, and the least difference kept - each
    // source's part of a context is its frequency there
    const contexts = [...new Set(sources.flatMap(({pairs}) => [...pairs.keys()]))].map((context) => {
        const followings = sources.filter(({pairs}) => pairs.has(context)).map(({part, pairs, wordCount}) => {
            const following = pairs.get(context);
            const total = [...following.values()].reduce((sum, count) => sum + count, 0);
            return {following, total, 'frequency': part * total / wordCount};
        });
        const frequency = followings.reduce((sum, source) => sum + source.frequency, 0);
        const backoff = followings.reduce((sum, {following, total, 'frequency': own}) =>
            sum + own / frequency * DISCOUNT * following.size / total, 0);
        return [context, [...new Set(followings.flatMap(({following}) => [...following.keys()]))].map((word) => {
            const [seen, discounted] = followings.reduce(([all, less], {following, total, 'frequency': own}) => {
                const count = following.get(word) ?? 0;
                return [all + own * count / total, less + own / frequency * Math.max(0, count - DISCOUNT) / total];
            }, [0, 0]);
            const probability = discounted + backoff * unigrams[word];
            return [word, probability, seen * Math.log(probability / (backoff * unigrams[word]))];
        })];
    });
    const differences = contexts.flatMap(([, list]) => list.map(([, , difference]) => difference)).sort((first, second) => second - first);
    const least = differences[Math.min(keepPairs, differences.length) - 1];

    // Each context's kept pairs, and its backoff weight
    const backoffs = {};
    const bigrams = {};
    for (const [context, list] of contexts) {
        const kept = list.filter(([, , difference]) => difference >= least);
        if (kept.length > 0) {
            const keptProbability = kept.reduce((sum, [, probability]) => sum + probability, 0);
            const keptUnigram = kept.reduce((sum, [word]) => sum + unigrams[word], 0);
            backoffs[context] = Math.log((1 - keptProbability) / (1 - keptUnigram));
            bigrams[context] = kept.map(([word, probability]) => [word, Math.log(probability)]);
        }
    }
    const all = addWords({
        words,
        phones,
        'unigrams': unigrams.map(Math.log),
        backoffs,
        bigrams
    }, Object.fromEntries(FILLERS.map((filler) => [filler, FILLER_PHONES[filler] ?? label(filler).phones])));
    const bytes = encodeWords(all);
    writeFileSync(outPath, bytes);
    const pairCount = Object.values(bigrams).reduce((sum, list) => sum + list.length, 0);
    console.log(`${outPath}: ${(bytes.length / 1e6).toFixed(2)} MB - ${all.words.length} words, ${pairCount} pairs, from ` +
        `${sentenceCount} sentences (${(sources.reduce((sum, {wordCount}) => sum + wordCount, 0) / 1e6).toFixed(1)} million words)`);
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
