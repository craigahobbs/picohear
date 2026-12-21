// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {Decoder, PHONES, phraseModel, phraseTriples} from '../lib/decoder.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// A small word list: "a", "cat", "at", "two" and "too" (homophones), and "tutor" (T UW T ER - "two" is its start)
const WORDS = {
    'words': ['a', 'cat', 'at', 'two', 'too', 'tutor'],
    'phones': ['AH', 'K AE T', 'AE T', 'T UW', 'T UW', 'T UW T ER'],
    'unigrams': [-1, -2, -2, -3, -3, -4, -1],
    'backoffs': {'6': -0.5, '0': -0.5},
    'bigrams': {'6': [[0, -0.2]], '0': [[3, -0.1], [1, -0.3]]}
};


// Frames that say phones ('-' is a blank) - each frame's phone 90% likely
function frames(...phones) {
    const out = new Float32Array(phones.length * 40).fill(Math.log(0.1 / 39));
    for (const [ix, phone] of phones.entries()) {
        out[ix * 40 + (phone === '-' ? 0 : PHONES.indexOf(phone) + 1)] = Math.log(0.9);
    }
    return out;
}


test('Decoder, a word', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('-', 'K', 'K', 'AE', '-', 'T', '-')), ['cat']);
});


// The words, with "too" likely before "a" and at the end, and "two" unlikely there
const HOMOPHONES = {
    ...WORDS,
    'backoffs': {...WORDS.backoffs, '3': -5},
    'bigrams': {...WORDS.bigrams, '6': [[0, -0.2], [3, -1]], '4': [[0, -0.1]]}
};


test('Decoder, homophones - the next word chooses', () => {
    const decoder = new Decoder(HOMOPHONES);
    assert.deepEqual(decoder.decode(frames('T', 'UW', '-', 'AH', '-')), ['too', 'a']);
});


test('Decoder, homophones - the end chooses', () => {
    const decoder = new Decoder(HOMOPHONES);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'T', 'UW', '-')), ['a', 'too']);
});


test('Decoder, words', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'K', 'AE', 'T', '-', 'AE', 'T')), ['a', 'cat', 'at']);
});


test('Decoder, homophones - the language model chooses', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'T', 'UW', '-')), ['a', 'two']);
    assert.deepEqual(decoder.decode(frames('T', 'UW', '-')), ['two']);
});


test('Decoder, a word that begins another', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('T', 'UW', 'T', 'ER')), ['tutor']);
    assert.deepEqual(decoder.decode(frames('T', 'UW', '-', 'T', 'UW')), ['two', 'two']);
});


test('Decoder, a repeated phone is one phone without a blank between', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('AH', 'AH', 'AH')), ['a']);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'AH')), ['a', 'a']);
});


test('Decoder, nothing said', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('-', '-', '-')), []);
    assert.deepEqual(decoder.decode(new Float32Array(0)), []);
});


test('Decoder, an unfinished word is no word', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('K', 'AE'), {'beam': 1}), []);
});


test('Decoder, options', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('K', 'AE', 'T'), {'beam': 4, 'lmWeight': 0.5, 'wordBonus': 1, 'threshold': -5}), ['cat']);
});


test('Decoder.languageModel', () => {
    const decoder = new Decoder(WORDS);
    assert.equal(decoder.languageModel(6, 0), -0.2);
    assert.equal(decoder.languageModel(6, 1), -0.5 - 2);
    assert.equal(decoder.languageModel(2, 1), -2);
});


test('Decoder.expect - the phrases are favored', () => {
    const decoder = new Decoder(WORDS);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'T', 'UW', '-')), ['a', 'two']);
    decoder.expect(phraseModel([{'text': 'a too', 'phones': 'AH | T UW'}, {'text': 'a zebra', 'phones': 'AH | Z IY B R AH'}]), 0.5);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'T', 'UW', '-')), ['a', 'too']);
    assert.ok(decoder.languageModel(0, 4) > Math.log(0.5));
    assert.equal(decoder.languageModel(1, 2), Math.log(0.5) - 2);
});


test('Decoder.expect - its weight', () => {
    const decoder = new Decoder(WORDS);
    decoder.expect(phraseModel([{'text': 'a too', 'phones': 'AH | T UW'}]), 0.01);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'T', 'UW', '-')), ['a', 'two']);
    assert.ok(Math.abs(decoder.languageModel(0, 3) - Math.log(0.99 * Math.exp(-0.1))) < 1e-9);

    // From 0 up to 1 - 0 is the general model alone
    decoder.expect(phraseModel([{'text': 'a too', 'phones': 'AH | T UW'}]), 0);
    assert.ok(Math.abs(decoder.languageModel(0, 3) + 0.1) < 1e-9);
    for (const weight of [1, -0.1, Number.NaN, '0.5']) {
        const error = new RangeError(`PicoHear: the phrases' weight is ${weight}, not from 0 up to 1`);
        assert.throws(() => decoder.expect(phraseModel([]), weight), error);
    }
    assert.equal(decoder.phraseWeight, 0);
});


// Two phrases whose last words are homophones ("two", "too"), the pairs' after "cat" alike - the word two before chooses
const HOMOPHONE_PHRASES = phraseModel([
    {'text': 'a cat two', 'phones': 'AH | K AE T | T UW'}, {'text': 'at cat too', 'phones': 'AE T | K AE T | T UW'}
]);


test('Decoder.expect - triples: the two words before choose the next', () => {
    const decoder = new Decoder(WORDS);
    decoder.expect(HOMOPHONE_PHRASES);
    assert.deepEqual(decoder.decode(frames('AH', '-', 'K', 'AE', 'T', '-', 'T', 'UW', '-')), ['a', 'cat', 'two']);
    assert.deepEqual(decoder.decode(frames('AE', 'T', '-', 'K', 'AE', 'T', '-', 'T', 'UW', '-')), ['at', 'cat', 'too']);
    assert.ok(Math.abs(decoder.languageModel(1, 4, decoder.tripleAfter(2, 1)) - Math.log(0.07 * Math.exp(-3) + 0.93)) < 1e-9);
    assert.ok(Math.abs(decoder.languageModel(1, 3, decoder.tripleAfter(2, 1)) - Math.log(0.07 * Math.exp(-3))) < 1e-9);
    assert.equal(decoder.tripleAfter(1, 4), -1);
    assert.equal(decoder.phraseWeight, 0.93);

    // Without them, the pairs alone - the general model chooses ("two") - and their weight
    decoder.expect({'pairs': HOMOPHONE_PHRASES.pairs});
    assert.deepEqual(decoder.decode(frames('AE', 'T', '-', 'K', 'AE', 'T', '-', 'T', 'UW', '-')), ['at', 'cat', 'two']);
    assert.equal(decoder.tripleAfter(2, 1), -1);
    assert.equal(decoder.phraseWeight, 0.97);
});


test('Decoder.expect - triples with a word not in the word list are skipped', () => {
    const decoder = new Decoder(WORDS);
    const triples = {'contexts': {'zebra': ['a', 0], 'a': ['zebra', 0, 'cat', 0]}, 'distributions': [['zebra', 0.5, 'too', 0.5]]};
    decoder.expect({'pairs': [['', 'a', 1], ['a', 'cat', 1]], triples});
    assert.deepEqual(decoder.tripleContexts, new Map([[0 * 7 + 1, 0]]));
    assert.deepEqual(decoder.tripleNext, [new Map([[4, 0.5]])]);
});


test('Decoder, the blank penalty - a faint phone is heard', () => {
    const decoder = new Decoder(WORDS);
    const logProbs = new Float32Array(40).fill(Math.log(0.05 / 38));
    logProbs[0] = Math.log(0.6);
    logProbs[1 + PHONES.indexOf('AH')] = Math.log(0.35);
    assert.deepEqual(decoder.decode(logProbs), ['a']);
    assert.deepEqual(decoder.decode(logProbs, {'blankPenalty': 0}), []);
});


test('Decoder, hypotheses with the same last word at the same phone are one - the beam holds another', () => {
    // "two a" and "too a", then K (likelier - "cat" begins) or AE ("at" begins), then T: "at" - with a beam of two,
    // "two a" and "too a" going on with K would be the beam
    const decoder = new Decoder(WORDS);
    const logProbs = frames('T', 'UW', '-', 'AH', '-', '-', 'T');
    logProbs.fill(Math.log(0.1 / 38), 5 * 40, 6 * 40);
    logProbs[5 * 40 + 1 + PHONES.indexOf('K')] = Math.log(0.5);
    logProbs[5 * 40 + 1 + PHONES.indexOf('AE')] = Math.log(0.4);
    assert.deepEqual(decoder.decode(logProbs, {'beam': 2}), ['two', 'a', 'at']);
});


test('Decoder, a phone that isn\'t one of PHONES', () => {
    const words = {...WORDS, 'phones': [...WORDS.phones.slice(0, 5), 'T UW1 T ER']};
    assert.throws(() => new Decoder(words), /^Error: PicoHear: "tutor" has a phone that isn't one of PHONES \("T UW1 T ER"\)$/);
});


test('Decoder, look-ahead - the likelier word outlasts the rarer, mid-word', () => {
    const decoder = new Decoder({
        'words': ['cat', 'bat'], 'phones': ['K AE T', 'B AE T'], 'unigrams': [-1, -5, -1], 'backoffs': {}, 'bigrams': {}
    });
    const logProbs = new Float32Array(3 * 40).fill(Math.log(0.1 / 38));
    logProbs[1 + PHONES.indexOf('K')] = Math.log(0.45);
    logProbs[1 + PHONES.indexOf('B')] = Math.log(0.45);
    logProbs[40 + 1 + PHONES.indexOf('AE')] = Math.log(0.9);
    logProbs[80 + 1 + PHONES.indexOf('T')] = Math.log(0.9);
    assert.deepEqual(decoder.decode(logProbs, {'beam': 1}), ['cat']);
});


test('Decoder.expect, look-ahead - an expected word outlasts a likelier one, mid-word', () => {
    const decoder = new Decoder({
        'words': ['cat', 'bat'], 'phones': ['K AE T', 'B AE T'], 'unigrams': [-1, -5, -1], 'backoffs': {}, 'bigrams': {}
    });
    const logProbs = new Float32Array(3 * 40).fill(Math.log(0.1 / 38));
    logProbs[1 + PHONES.indexOf('K')] = Math.log(0.45);
    logProbs[1 + PHONES.indexOf('B')] = Math.log(0.45);
    logProbs[40 + 1 + PHONES.indexOf('AE')] = Math.log(0.9);
    logProbs[80 + 1 + PHONES.indexOf('T')] = Math.log(0.9);
    decoder.expect(phraseModel([{'text': 'bat', 'phones': 'B AE T'}]));
    assert.deepEqual(decoder.decode(logProbs, {'beam': 1}), ['bat']);
    assert.equal(decoder.phraseLookahead.get(2).get(decoder.wordNodes[1]), Math.log(0.97));
});


test('phraseModel', () => {
    assert.deepEqual(phraseModel([{'text': 'a too', 'phones': 'AH | T UW'}, {'text': 'a cat a', 'phones': 'AH | K AE T | AH'}]), {
        'words': {'a': 'AH', 'too': 'T UW', 'cat': 'K AE T'},
        'pairs': [['', 'a', 2], ['a', 'too', 1], ['a', 'cat', 1], ['a', '', 1], ['too', '', 1], ['cat', 'a', 1]],
        'triples': {'contexts': {'': ['a', 0], 'cat': ['a', 1]}, 'distributions': [['cat', 0.5, 'too', 0.5], ['', 1]]}
    });
});


test('phraseTriples - the two words that narrow the next words, their probabilities to two digits, shared', () => {
    const pairs = [['', 'a', 1], ['a', 'b', 1], ['a', 'c', 1], ['a', 'd', 1], ['a', 'e', 1], ['b', '', 1]];
    const triples = [
        // As many next words as the pairs' (none narrowed), or the second word without pairs: left out
        ['', 'a', 'b', 1], ['', 'a', 'c', 1], ['', 'a', 'd', 1], ['', 'a', 'e', 1], ['k', 'b', '', 1], ['x', 'y', 'z', 1],

        // In order, to two digits, and the same probabilities shared
        ['k', 'a', 'd', 1], ['k', 'a', 'b', 2], ['k', 'a', 'c', 1],
        ['m', 'a', 'b', 4], ['m', 'a', 'c', 2], ['m', 'a', 'd', 2],
        ['n', 'a', 'c', 1], ['n', 'a', 'b', 2]
    ];
    assert.deepEqual(phraseTriples(pairs, triples), {
        'contexts': {'k': ['a', 0], 'm': ['a', 0], 'n': ['a', 1]},
        'distributions': [['b', 0.5, 'c', 0.25, 'd', 0.25], ['b', 0.67, 'c', 0.33]]
    });
});


test('phraseModel, phrases that aren\'t a list of words and their phones', () => {
    for (const phrases of ['go back', null, {'text': 'a', 'phones': 'AH'}]) {
        assert.throws(() => phraseModel(phrases), new TypeError('PicoHear: the phrases are a list'));
    }
    const good = {'text': 'a', 'phones': 'AH'};
    for (const phrase of ['a too', null, 42, {'text': 'a too'}, {'phones': 'AH | T UW'}, {'text': ['a'], 'phones': 'AH'}]) {
        const error = new TypeError("PicoHear: phrase 1 isn't its words and their phones ({'text', 'phones'})");
        assert.throws(() => phraseModel([good, phrase]), error);
    }
});


test('phraseModel, a phrase that isn\'t its words, each with its phones', () => {
    const error = (text, phones) => new Error(`PicoHear: the phrase "${text}" isn't its words, each with its phones ("${phones}")`);
    for (const [text, phones] of [['a too', 'AH T UW'], ['a too ', 'AH | T UW'], ['a  too', 'AH | | T UW'], ['a', 'AH | T UW'], ['', '']]) {
        assert.throws(() => phraseModel([{text, phones}]), error(text, phones));
    }
});
