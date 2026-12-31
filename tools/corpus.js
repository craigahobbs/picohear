// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The training texts: the pinned books' sentences (train/data/books.json), each as PicoVox's front end says it - its
// words (numbers and abbreviations spelled out) and each word's phones (PicoVox's G2P network). The phones are the
// recognizer's labels, so PicoVox's pronunciations are the one definition of how a word sounds.
//
//     node tools/corpus.js <out.jsonl>
//
// Each line: {"id", "book", "text" (the words, space-separated), "phones" (each word's phones, space-separated)}

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {setPronouncer, textToPhrases} from 'picovox/lib/lexicon.js';
import {speechText, splitSentences} from 'picovox/lib/sentences.js';
import {Buffer} from 'node:buffer';
import {createHash} from 'node:crypto';
import {loadG2p} from 'picovox/lib/g2p.js';
import process from 'node:process';

const ROOT = new URL('..', import.meta.url).pathname;
const {g2pModel} = await import('picovox/lib/models/g2pModel.js');
setPronouncer(await loadG2p(g2pModel));


// Fetch a URL's bytes - retried after a rate limit or a server error (the Wayback Machine limits its rate)
async function fetchBytes(url, attempts = 5) {
    for (let attempt = 1; ; attempt += 1) {
        const response = await fetch(url);
        if (response.ok || attempt === attempts || (response.status !== 429 && response.status < 500)) {
            return response.ok ? Buffer.from(await response.arrayBuffer()) : null;
        }
        await new Promise((resolve) => {
            setTimeout(resolve, 5000 * attempt);
        });
    }
}


// A pinned book's text (cached in downloads/books/), checked by its SHA-256 - an error if no source matches (a book
// skipped would be another corpus)
async function bookText({name, url, sha256, archive}, root) {
    const path = `${root}downloads/books/${name}.txt`;
    if (!existsSync(path)) {
        mkdirSync(`${root}downloads/books`, {'recursive': true});
        for (const source of [url, archive].filter((value) => value !== undefined)) {
            const bytes = await fetchBytes(source);
            if (bytes !== null && createHash('sha256').update(bytes).digest('hex') === sha256) {
                writeFileSync(path, bytes);
                break;
            }
        }
        if (!existsSync(path)) {
            throw new Error(`${name}: no source matches its SHA-256`);
        }
    }
    return readFileSync(path, 'utf8');
}


// A book's body - between Project Gutenberg's start and end marks - as paragraphs of single-spaced text
function paragraphs(text) {
    const start = text.search(/\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n/);
    const end = text.search(/\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG/);
    const body = text.slice(start < 0 ? 0 : text.indexOf('\n', start) + 1, end < 0 ? text.length : end);
    return body.replace(/\r/g, '').split(/\n\s*\n/).map((paragraph) => paragraph.replace(/\s+/g, ' ').trim()).
        filter((paragraph) => paragraph !== '');
}


// Main - each book's sentences of 3 to 24 words, with their phones; a sentence's id is a hash of its words. root is the
// directory of train/data/books.json and downloads/books/.
export async function main([outPath], root = ROOT) {
    const {books} = JSON.parse(readFileSync(`${root}train/data/books.json`, 'utf8'));
    const seen = new Set();
    const lines = [];
    for (const book of books) {
        const body = await bookText(book, root);
        let count = 0;
        for (const paragraph of paragraphs(body)) {
            for (const sentence of splitSentences(paragraph)) {
                const words = textToPhrases(speechText(sentence.text)).flatMap((phrase) => phrase.words);
                if (words.length < 3 || words.length > 24 ||
                    words.some((word) => word.phones.length === 0 || !/^[a-z']+$/i.test(word.text))) {
                    continue;
                }
                const text = words.map((word) => word.text.toLowerCase()).join(' ');
                if (seen.has(text)) {
                    continue;
                }
                seen.add(text);
                const phones = words.map((word) => word.phones.map((phone) => phone.ph).join(' ')).join(' | ');
                const id = createHash('sha256').update(text).digest('hex').slice(0, 16);
                lines.push(JSON.stringify({id, 'book': book.name, text, phones}));
                count += 1;
            }
        }
        console.log(`${book.name}: ${count} sentences`);
    }
    writeFileSync(outPath, `${lines.join('\n')}\n`);
    console.log(`${outPath}: ${lines.length} sentences`);
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
