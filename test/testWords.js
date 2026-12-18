// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {encodeWords, parseWords} from '../lib/words.js';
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
