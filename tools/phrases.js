// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// A site's expected phrases, for the decoder to favor: voice-commands' commands file (../voice-commands - its phrase
// patterns expanded by its compiler), each phrase in spoken form with its phones (tools/librispeech.js's label - PicoVox
// speaks the numbers). A number slot ("{amount:1-10000}") is a few numbers in its range; a list slot ("{payee}") each of
// the list's values (a fixed one, "{payee=Savings}", is unspoken - it marks the value); a gap ("...") ends the phrase
// there and begins another. The filler sounds (tools/fillers.js) are phrases, too: expected, so a filler isn't heard as
// a command.
//
//     node tools/phrases.js <commands.json> <phrases.jsonl>
//
// Each line of phrases.jsonl is {"text", "phones"}, as tools/corpus.js's sentences.

import {readFileSync, writeFileSync} from 'node:fs';
import {FILLERS} from './fillers.js';
import {label} from './librispeech.js';
import process from 'node:process';

const {expandPhrase} = await import(new URL('../../voice-commands/build/compileCommands.mjs', import.meta.url));
// A number slot's numbers - a sample, each first and last number word (one to nineteen, the tens, hundreds, and
// thousands); and all (each number to a hundred, then each ten to a thousand, then each hundred)
const SAMPLE_NUMBERS = [
    ...Array.from({'length': 20}, (_, ix) => ix + 1), 25, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200, 300, 400, 500, 600, 700,
    800, 900, 1000, 1200, 1500, 2000, 2500, 5000, 10000
];
const ALL_NUMBERS = [
    ...Array.from({'length': 100}, (_, ix) => ix + 1), ...Array.from({'length': 90}, (_, ix) => 110 + 10 * ix),
    ...Array.from({'length': 90}, (_, ix) => 1100 + 100 * ix), 10000
];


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

// Each phrase, its slots filled and its gaps split - a number slot with the sample numbers, and in a pattern's first
// phrase every number (how number words follow each other)
const phrases = new Set();
const fill = (phrase, first) => {
    const slot = /\{(\w+)(?::(\d+)-(\d+)|=([^}\s]+))?\}/.exec(phrase);
    if (slot === null) {
        for (const part of phrase.split('...')) {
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
        values = (first ? ALL_NUMBERS : SAMPLE_NUMBERS).filter((number) => number >= low && number <= high).map(String);
    }
    for (const [ix, value] of values.entries()) {
        fill(phrase.replace(slot[0], value).replace(/ +/g, ' ').trim(), first && ix === 0);
    }
};
for (const pattern of patterns) {
    for (const [ix, phrase] of expandPhrase(pattern, words).entries()) {
        fill(phrase, ix === 0);
    }
}
for (const filler of FILLERS) {
    phrases.add(filler);
}
const lines = new Set([...phrases].map((phrase) => JSON.stringify(label(phrase))));
writeFileSync(outPath, `${[...lines].join('\n')}\n`);
console.log(`${outPath}: ${lines.size} phrases from ${patterns.length} patterns`);
