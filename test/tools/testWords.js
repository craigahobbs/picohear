// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {logged, runTool, tempDir} from '../helpers.js';
import {readFileSync, writeFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
import {gzipSync} from 'node:zlib';
import {main} from '../../tools/words.js';
import {parseWords} from '../../lib/words.js';
import test from 'node:test';


// The filler sounds, as PicoVox says them - added to every word list
const FILLERS = {
    'hmm': 'HH AH M', 'mm': 'M', 'mhm': 'AH M HH AH M', 'huh': 'HH AH', 'uh': 'AH', 'um': 'AH M', 'ah': 'AA', 'oh': 'OW', 'er': 'ER'
};


// Write the corpus's sentences ([id, text, phones] each) and the language model text's lines - the text's path
function writeText(dir, sentences, lines) {
    writeFileSync(`${dir}/sentences.jsonl`, `${sentences.map(([id, text, phones]) => JSON.stringify({id, text, phones})).join('\n')}\n`);
    writeFileSync(`${dir}/text.gz`, gzipSync(`${lines.join('\n')}\n`));
    return `${dir}/text.gz`;
}


// "a cat" three times ("a" once as EY) and a held-out sentence (0x0032 is 50); every other line is "A DOG", once
const SENTENCES = [
    ['0001aaaaaaaaaaaa', 'a cat', 'AH | K AE T'],
    ['0002aaaaaaaaaaaa', 'a cat', 'EY | K AE T'],
    ['0032aaaaaaaaaaaa', 'a bird', 'AH | B ER D'],
    ['0003aaaaaaaaaaaa', 'a cat', 'AH | K AE T']
];
const LINES = ['', 'NOT READ', 'A DOG', 'NOT READ'];


test('words', async (context) => {
    const dir = tempDir(context);
    const text = writeText(dir, SENTENCES, LINES);
    const output = logged(context);
    await main([`${dir}/sentences.jsonl`, `${dir}/words.bin`, '--every=2', '--pairs=3'], () => Promise.resolve(text));
    assert.deepEqual(output, [`${dir}/words.bin: 0.00 MB - 12 words, 3 pairs, from 4 sentences (0.0 million words)`]);

    // The words by their counts, and the fillers - "a" as it's most often said, "dog" (not the corpus's) as PicoVox says it
    const {words, phones, unigrams, backoffs, bigrams} = parseWords(readFileSync(`${dir}/words.bin`));
    assert.deepEqual(words, ['a', 'cat', 'dog', ...Object.keys(FILLERS)]);
    assert.deepEqual(phones, ['AH', 'K AE T', 'D AO G', ...Object.values(FILLERS)]);

    // Of the five pairs, one ends with each word, and two with the boundary (12): the unigrams are log 1/5 and log 2/5
    assert.deepEqual(unigrams, [...new Array(12).fill(-1.6), -0.9]);

    // The three pairs that most change the model - "dog"'s don't. The boundary, then "a" (4 of 4): (4 - 0.75) / 4 +
    // 0.75 / 4 / 5 = 0.85. "a cat" (3 of 4, of two pairs): (3 - 0.75) / 4 + 2 * 0.75 / 4 / 5 = 0.6375. "cat", then the
    // boundary (3 of 3): (3 - 0.75) / 3 + 0.75 / 3 * 2 / 5 = 0.85.
    assert.deepEqual(bigrams, {'0': [[1, -0.5]], '1': [[12, -0.2]], '12': [[0, -0.2]]});

    // The probability left over, over the unigrams left: 0.3625 / 0.8, 0.15 / 0.6, and 0.15 / 0.8
    assert.deepEqual(backoffs, {'0': -0.8, '1': -1.4, '12': -1.7});
});


test('words, everyday sentences', async (context) => {
    const dir = tempDir(context);
    const text = writeText(dir, SENTENCES, LINES);
    writeFileSync(`${dir}/everyday.jsonl`, [
        {'id': '0001bbbbbbbbbbbb', 'text': 'hmm a dog', 'phones': 'HH M | AH | D AA G'},
        {'id': '0032bbbbbbbbbbbb', 'text': 'an app', 'phones': 'AE N | AE P'}
    ].map((sentence) => JSON.stringify(sentence)).join('\n'));
    logged(context);
    const args = [`${dir}/sentences.jsonl`, `${dir}/words.bin`, '--every=2', `--everyday=${dir}/everyday.jsonl`, '--share=0.5'];
    await main(args, () => Promise.resolve(text));

    // The words by their frequencies, half the books' and half the everyday sentences' - "dog" (1/8 and 1/3) is before "cat"
    // (3/8 and none). "dog" is as the everyday sentences say it, and "hmm" as the fillers do. The held-out sentence isn't read.
    const {words, phones, unigrams, bigrams} = parseWords(readFileSync(`${dir}/words.bin`));
    assert.deepEqual(words, ['a', 'dog', 'cat', 'hmm', ...Object.keys(FILLERS).slice(1)]);
    assert.deepEqual(phones.slice(0, 4), ['AH', 'D AA G', 'K AE T', 'HH AH M']);

    // Half of each source's: "a" and "dog" 1/5 and 1/4, "cat" 1/5 and 1/8 (half a pair), "hmm" 1/10 and 1/4, the boundary
    // 2/5 and 1/4
    assert.deepEqual([...unigrams.slice(0, 4), unigrams.at(-1)], [-1.5, -1.5, -1.8, -1.7, -1.1]);

    // After "a", the books count 0.6 (4 of 8 words) and the everyday sentences 0.4 (1 of 3), so what's left for the unigrams
    // is 0.6 * 2 * 0.75 / 4 + 0.4 * 0.75 = 0.525: "cat" is 0.6 * 2.25 / 4 + 0.525 * 0.1625 = 0.42, and "dog" is
    // 0.6 * 0.25 / 4 + 0.4 * 0.25 + 0.525 * 0.225 = 0.26. After the boundary, the same: "a" is 0.58, and "hmm" 0.17.
    const following = (word) => Object.fromEntries(bigrams[word]);
    assert.deepEqual(following(0), {'1': -1.4, '2': -0.9});
    assert.deepEqual(following(12), {'0': -0.5, '3': -1.8});

    // After a word of one source, that source's alone - "cat" and "hmm"
    assert.deepEqual([following(1), following(2), following(3)], [{'12': -0.7}, {'12': -0.2}, {'0': -0.9}]);
});


test('words, a word that\'s said as another', async (context) => {
    const dir = tempDir(context);
    const text = writeText(dir, SENTENCES.slice(0, 1), ['', 'MR DOG']);
    logged(context);
    await main([`${dir}/sentences.jsonl`, `${dir}/words.bin`, '--every=1'], () => Promise.resolve(text));

    // "mr" ("mister") is left out - so "dog", after it alone, ends no pair, and is counted as half of one of four
    const {words, unigrams, bigrams} = parseWords(readFileSync(`${dir}/words.bin`));
    assert.deepEqual(words, ['a', 'cat', 'dog', ...Object.keys(FILLERS)]);
    assert.deepEqual(unigrams, [-1.4, -1.4, -2.1, ...new Array(9).fill(-2.1), -0.7]);

    // Each word's one pair: (1 - 0.75) + 0.75 / 4 - the boundary's, 0.25 + 0.75 / 2
    assert.deepEqual(bigrams, {'0': [[1, -0.8]], '1': [[12, -0.5]], '2': [[12, -0.5]], '12': [[0, -0.8]]});
});


test('words, the most common', async (context) => {
    const dir = tempDir(context);
    const text = writeText(dir, SENTENCES, LINES);
    logged(context);
    await main([`${dir}/sentences.jsonl`, `${dir}/words.bin`, '--every=2', '--vocabulary=2'], () => Promise.resolve(text));
    const {words, bigrams} = parseWords(readFileSync(`${dir}/words.bin`));
    assert.deepEqual(words, ['a', 'cat', ...Object.keys(FILLERS)]);
    assert.deepEqual(Object.keys(bigrams), ['0', '1', '11']);
});


test('words, the command line', async (context) => {
    const dir = tempDir(context);

    // By default, every 40th line - the first and the 41st
    const text = writeText(dir, SENTENCES, ['', ...new Array(39).fill('NOT READ'), 'A DOG']);
    const result = await runTool('words.js', [`${dir}/sentences.jsonl`, `${dir}/words.bin`], {'./librispeech.js': `
        export {label} from '${new URL('../../tools/librispeech.js', import.meta.url)}';
        export const lmText = async () => '${text}';
    `});
    assert.deepEqual(result, {
        'status': 0,
        'stdout': `${dir}/words.bin: 0.00 MB - 12 words, 5 pairs, from 4 sentences (0.0 million words)\n`,
        'stderr': ''
    });
    assert.deepEqual(parseWords(readFileSync(`${dir}/words.bin`)).words, ['a', 'cat', 'dog', ...Object.keys(FILLERS)]);
});
