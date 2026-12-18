// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// A site's expected phrases, for the decoder to favor: voice-commands' commands file (../voice-commands - its phrase
// patterns expanded by its compiler), each phrase in spoken form with its phones (tools/librispeech.js's label - PicoVox
// speaks the numbers). A number slot ("{amount:1-10000}") is a few numbers in its range; a list slot ("{payee}") each of
// the list's values (a fixed one, "{payee=Savings}", is unspoken - it marks the value); a gap ("...") ends the phrase there and begins
// another.
//
//     node tools/phrases.js <commands.json> <phrases.jsonl>
//
// Each line of phrases.jsonl is {"text", "phones"}, as tools/corpus.js's sentences.

import {readFileSync, writeFileSync} from 'node:fs';
import {label} from './librispeech.js';
import process from 'node:process';

const {expandPhrase} = await import(new URL('../../voice-commands/build/compileCommands.mjs', import.meta.url));
const SAMPLE_NUMBERS = [1, 2, 3, 5, 7, 10, 12, 15, 20, 25, 40, 50, 75, 100, 150, 200, 250, 500, 1000, 1500, 2000, 5000, 10000];


// Main
const [commandsPath, outPath] = process.argv.slice(2);
const tree = JSON.parse(readFileSync(commandsPath, 'utf8'));
const words = tree.words ?? {};
const patterns = [...(tree.prefixes ?? []), ...(tree.suffixes ?? [])];
const walk = (nodes) => {
    for (const node of nodes) {
        patterns.push(...(node.examples ?? []), ...(node.phrases ?? []));
        walk(node.commands ?? []);
    }
};
walk(tree.commands);
for (const question of tree.questions ?? []) {
    walk(question.answers ?? []);
}
const lists = tree.lists ?? {};
const listValues = Object.fromEntries(Object.entries(lists).map(([name, values]) => [name, Object.values(values).flatMap((pattern) => expandPhrase(pattern, words))]));

// Each phrase, its slots filled and its gaps split
const phrases = new Set();
const fill = (phrase) => {
    const slot = /\{(\w+)(?::(\d+)-(\d+)|=([^}\s]+))?\}/.exec(phrase);
    if (slot === null) {
        for (const part of phrase.split(' ... ').flatMap((piece) => piece.split('...'))) {
            if (part.trim() !== '') {
                phrases.add(part.trim());
            }
        }
        return;
    }
    let values;
    if (slot[4] !== undefined) {
        values = [''];
    } else if (slot[1] in lists) {
        values = listValues[slot[1]];
    } else {
        const [low, high] = [Number(slot[2] ?? 0), Number(slot[3] ?? 1000)];
        values = SAMPLE_NUMBERS.filter((number) => number >= low && number <= high).map(String);
    }
    for (const value of values) {
        fill(phrase.replace(slot[0], value).replace(/ +/g, ' ').trim());
    }
};
for (const pattern of patterns) {
    for (const phrase of expandPhrase(pattern, words)) {
        fill(phrase);
    }
}
const lines = [...phrases].map((phrase) => JSON.stringify(label(phrase)));
writeFileSync(outPath, `${[...new Set(lines)].join('\n')}\n`);
console.log(`${outPath}: ${new Set(lines).size} phrases from ${patterns.length} patterns`);
