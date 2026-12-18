// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {addWords, encodeWords, parseWords} from '../lib/words.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


test('encodeWords, parseWords', () => {
    const words = {
        'words': ['a', 'café', 'at'],
        'phones': ['AH', 'K AE F EY', 'AE T'],
        'unigrams': [-1, -2.04, -2, -0.5],
        'backoffs': {'0': -0.5, '3': -0.25},
        'bigrams': {'3': [[2, -1.5], [0, -0.2]], '0': [[1, -0.3]]}
    };
    const bytes = encodeWords(words);
    // the count; the words; the phones; the unigrams; the contexts (count, backoff, and pairs - or count alone)
    assert.equal(bytes.length, 1 + (2 + 6 + 3) + (2 + 5 + 3) + 4 + (4 + 1 + 1 + 6));
    assert.deepEqual(parseWords(bytes), {
        'words': ['a', 'café', 'at'],
        'phones': ['AH', 'K AE F EY', 'AE T'],
        'unigrams': [-1, -2, -2, -0.5],
        'backoffs': {'0': -0.5, '3': -0.3},
        'bigrams': {'0': [[1, -0.3]], '3': [[0, -0.2], [2, -1.5]]}
    });
});


test('encodeWords, parseWords - many words (two-byte varints), and the least log-probability', () => {
    const count = 300;
    const words = {
        'words': Array.from({'length': count}, (_, ix) => `w${ix}`),
        'phones': Array.from({'length': count}, () => 'AH'),
        'unigrams': Array.from({'length': count + 1}, () => -40),
        'backoffs': {'0': -1},
        'bigrams': {'0': [[0, -1], [299, -2]]}
    };
    const parsed = parseWords(encodeWords(words));
    assert.equal(parsed.words.length, count);
    assert.equal(parsed.words[299], 'w299');
    assert.equal(parsed.unigrams[0], -25.5);
    assert.deepEqual(parsed.bigrams, {'0': [[0, -1], [299, -2]]});
});


test('addWords', () => {
    const words = {
        'words': ['a', 'cat'],
        'phones': ['AH', 'K AE T'],
        'unigrams': [-1, -3, -0.5],
        'backoffs': {'0': -0.5, '2': -0.25},
        'bigrams': {'2': [[0, -0.2], [1, -2]], '0': [[2, -0.7], [1, -0.3]]}
    };
    const phrases = [{'text': 'a dog', 'phones': 'AH | D AO G'}, {'text': 'dog cat bird', 'phones': 'D AO G | K AE T | B ER D'}];
    assert.deepEqual(addWords(words, phrases), {
        'words': ['a', 'cat', 'dog', 'bird'],
        'phones': ['AH', 'K AE T', 'D AO G', 'B ER D'],
        'unigrams': [-1, -3, -3, -3, -0.5],
        'backoffs': {'0': -0.5, '4': -0.25},
        'bigrams': {'4': [[0, -0.2], [1, -2]], '0': [[4, -0.7], [1, -0.3]]}
    });
    assert.deepEqual(addWords(words, [{'text': 'a cat', 'phones': 'AH | K AE T'}]), words);
});
