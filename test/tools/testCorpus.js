// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {instantTimers, logged, network, runTool, tempDir, textHash} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {createHash} from 'node:crypto';
import {main} from '../../tools/corpus.js';
import test from 'node:test';


// Two books - the first with Project Gutenberg's marks, a sentence said twice, and sentences too short and too long; the
// second without marks, and a sentence the first has
const LONG = `The cat ${'and the cat '.repeat(8)}sat.`;
const FIRST = `This is the header.\r
*** START OF THE PROJECT GUTENBERG EBOOK CATS ***\r
\r
The cat sat. The two\r
cats   sat down.\r
\r
\r
A cat. The cat sat! ${LONG} The cat's hat fell.\r
\r
*** END OF THE PROJECT GUTENBERG EBOOK CATS ***\r
This is the footer.\r
`;
const SECOND = 'The cat sat.\n\nThe cat had 3 dogs.\n';
const LINES = [
    {'id': textHash('the cat sat'), 'book': 'first', 'text': 'the cat sat', 'phones': 'DH AH | K AE T | S AE T'},
    {
        'id': textHash('the two cats sat down'), 'book': 'first', 'text': 'the two cats sat down',
        'phones': 'DH AH | T UW | K AE T S | S AE T | D AW N'
    },
    {
        'id': textHash('the cat\'s hat fell'), 'book': 'first', 'text': 'the cat\'s hat fell',
        'phones': 'DH AH | K AE T S | HH AE T | F EH L'
    },
    {
        'id': textHash('the cat had three dogs'), 'book': 'second', 'text': 'the cat had three dogs',
        'phones': 'DH AH | K AE T | HH AE D | TH R IY | D AA G Z'
    }
];


// A book's pin
const pin = (name, text, sources) => ({name, 'sha256': createHash('sha256').update(text).digest('hex'), ...sources});


// Write the pinned books - the root directory's path
function writeBooks(dir, books) {
    mkdirSync(`${dir}/train/data`, {'recursive': true});
    writeFileSync(`${dir}/train/data/books.json`, JSON.stringify({books}));
    return `${dir}/`;
}


// The lines of a file of JSON lines
const readLines = (path) => readFileSync(path, 'utf8').trimEnd().split('\n').map((line) => JSON.parse(line));


test('corpus', async (context) => {
    const dir = tempDir(context);
    const root = writeBooks(dir, [
        pin('first', FIRST, {'url': 'https://books/first', 'archive': 'https://archive/first'}),
        pin('second', SECOND, {'url': 'https://books/second'})
    ]);
    const output = logged(context);
    const delays = instantTimers(context);

    // The first book's source is busy, then has another text - its archive has it
    const requests = network(context, {
        'https://books/first': [429, 503, 'Another text'],
        'https://archive/first': [FIRST],
        'https://books/second': [SECOND]
    });
    await main([`${dir}/sentences.jsonl`], root);
    assert.deepEqual(readLines(`${dir}/sentences.jsonl`), LINES);
    assert.deepEqual(output, ['first: 3 sentences', 'second: 1 sentences', `${dir}/sentences.jsonl: 4 sentences`]);
    assert.deepEqual(requests.map(([url]) => url), [
        'https://books/first', 'https://books/first', 'https://books/first', 'https://archive/first', 'https://books/second'
    ]);
    assert.deepEqual(delays, [5000, 10000]);
    assert.equal(readFileSync(`${dir}/downloads/books/first.txt`, 'utf8'), FIRST);

    // The books are downloaded once
    await main([`${dir}/again.jsonl`], root);
    assert.deepEqual(readLines(`${dir}/again.jsonl`), LINES);
    assert.equal(requests.length, 5);
});


test('corpus, a book no source has', async (context) => {
    const dir = tempDir(context);
    const root = writeBooks(dir, [pin('first', FIRST, {'url': 'https://books/first', 'archive': 'https://archive/first'})]);
    const delays = instantTimers(context);

    // A book that isn't found isn't tried again; a server's error is, four times
    const requests = network(context, {'https://books/first': [404], 'https://archive/first': [500, 500, 500, 500, 500]});
    await assert.rejects(main([`${dir}/sentences.jsonl`], root), {'message': 'first: no source matches its SHA-256'});
    assert.equal(requests.length, 6);
    assert.deepEqual(delays, [5000, 10000, 15000, 20000]);
    assert.ok(!existsSync(`${dir}/downloads/books/first.txt`));
    assert.ok(!existsSync(`${dir}/sentences.jsonl`));
});


test('corpus, the command line', async (context) => {
    const dir = tempDir(context);
    writeBooks(dir, [pin('second', SECOND, {})]);
    mkdirSync(`${dir}/downloads/books`, {'recursive': true});
    writeFileSync(`${dir}/downloads/books/second.txt`, SECOND);

    // The tool's file system - this directory in place of the project's
    const root = new URL('../../', import.meta.url).pathname;
    const result = await runTool('corpus.js', [`${dir}/sentences.jsonl`], {'node:fs': `
        import * as fs from 'node:fs';
        const moved = (path) => path.replace('${root}', '${dir}/');
        export const existsSync = (path) => fs.existsSync(moved(path));
        export const mkdirSync = (path, options) => fs.mkdirSync(moved(path), options);
        export const readFileSync = (path, options) => fs.readFileSync(moved(path), options);
        export const writeFileSync = (path, data) => fs.writeFileSync(moved(path), data);
    `});
    assert.deepEqual(result, {
        'status': 0, 'stdout': `second: 2 sentences\n${dir}/sentences.jsonl: 2 sentences\n`, 'stderr': ''
    });
    assert.deepEqual(readLines(`${dir}/sentences.jsonl`).map(({text}) => text), ['the cat sat', 'the cat had three dogs']);
});
