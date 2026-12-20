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
    // "PHW" and the version; the count; the words; the phones; the unigrams; the contexts (count, backoff, and pairs - or
    // count alone)
    assert.deepEqual([...bytes.subarray(0, 4)], [0x50, 0x48, 0x57, 1]);
    assert.equal(bytes.length, 4 + 1 + (2 + 6 + 3) + (2 + 5 + 3) + 4 + (4 + 1 + 1 + 6));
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
        'words': Array.from({'length': count}, (_unused, ix) => `w${ix}`),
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


test('encodeWords, a phone that isn\'t one', () => {
    const words = {'words': ['a', 'cat'], 'phones': ['AH', 'K AE0 T'], 'unigrams': [-1, -1, -1], 'backoffs': {}, 'bigrams': {}};
    assert.throws(() => encodeWords(words), /^Error: PicoHear: "cat" has a phone that isn't one of PHONES \("K AE0 T"\)$/);
});


test('parseWords, a file that isn\'t one - truncated, another file, or another version', () => {
    const words = {
        'words': ['a', 'cat'],
        'phones': ['AH', 'K AE T'],
        'unigrams': [-1, -3, -0.5],
        'backoffs': {'2': -0.25},
        'bigrams': {'2': [[0, -0.2], [1, -2]]}
    };
    const bytes = encodeWords(words);
    const error = (why) => new RegExp(`^Error: PicoHear: the word file is truncated or corrupt \\(${why}\\)$`);
    const changed = (ix, value) => {
        const copy = bytes.slice();
        copy[ix] = value;
        return copy;
    };
    assert.throws(() => parseWords(new Uint8Array(0)), error('not a word file'));
    assert.throws(() => parseWords(changed(0, 0x7b)), error('not a word file'));
    assert.throws(() => parseWords(changed(3, 2)), /^Error: PicoHear: the word file is format version 2, not 1$/);

    // Truncated anywhere - or with more after its end
    for (let length = 4; length < bytes.length; length += 1) {
        assert.throws(() => parseWords(bytes.subarray(0, length)), error('it ends early|its word count'));
    }
    assert.throws(() => parseWords(new Uint8Array([...bytes, 0])), error('bytes after its end'));

    // A word count larger than the file, a word that isn't UTF-8, a phone class that isn't a phone, and a word pair's word
    // past the boundary
    assert.throws(() => parseWords(new Uint8Array([...bytes.subarray(0, 4), 0xff, 0xff, 0xff, 0xff, 0x0f])), error('its word count'));
    assert.throws(() => parseWords(changed(6, 0xff)), error('a word'));
    assert.throws(() => parseWords(changed(12, 40)), error('a phone'));
    assert.throws(() => parseWords(changed(12, 0)), error('a phone'));
    assert.throws(() => parseWords(changed(bytes.length - 2, 3)), error('a word pair'));
    assert.deepEqual(parseWords(bytes).bigrams, {'2': [[0, -0.2], [1, -2]]});
});


test('addWords', () => {
    const words = {
        'words': ['a', 'cat'],
        'phones': ['AH', 'K AE T'],
        'unigrams': [-1, -3, -0.5],
        'backoffs': {'0': -0.5, '2': -0.25},
        'bigrams': {'2': [[0, -0.2], [1, -2]], '0': [[2, -0.7], [1, -0.3]]}
    };
    assert.deepEqual(addWords(words, {'a': 'AH', 'dog': 'D AO G', 'cat': 'K AE T', 'bird': 'B ER D'}), {
        'words': ['a', 'cat', 'dog', 'bird'],
        'phones': ['AH', 'K AE T', 'D AO G', 'B ER D'],
        'unigrams': [-1, -3, -3, -3, -0.5],
        'backoffs': {'0': -0.5, '4': -0.25},
        'bigrams': {'4': [[0, -0.2], [1, -2]], '0': [[4, -0.7], [1, -0.3]]}
    });
    assert.deepEqual(addWords(words, {'a': 'AH', 'cat': 'K AE T'}), words);
});
