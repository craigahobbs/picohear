// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The word error rate of the decoder on a model's saved phone log-probabilities (python -m picohear_train.outputs)
//
//     node tools/wer.js <words.bin or lib/models/wordModel.js> <outputs prefix> [--beam=<n>] [--lm-weight=<weight>] [--word-bonus=<bonus>]
//         [--blank-penalty=<penalty>] [--limit=<clips>] [--examples=<count>] [--site] [--phrase-weight=<weight>]
//
// With --site, the decoder expects voice-commands' bank site's phrases (../voice-commands - its compiler's phrase
// model). The decoder's options default to its own (lib/decoder.js's decode).

import {SITE, siteCommands} from './site.js';
import {addWords, parseWords} from '../lib/words.js';
import {Decoder} from '../lib/decoder.js';
import {modelFile} from './modelModule.js';
import process from 'node:process';
import {readFileSync} from 'node:fs';


// Edit distance between two sequences
function editDistance(first, second) {
    let previous = Array.from({'length': second.length + 1}, (_unused, ix) => ix);
    for (let ix = 1; ix <= first.length; ix += 1) {
        const current = [ix];
        for (let jx = 1; jx <= second.length; jx += 1) {
            current.push(Math.min(previous[jx] + 1, current[jx - 1] + 1, previous[jx - 1] + (first[ix - 1] === second[jx - 1] ? 0 : 1)));
        }
        previous = current;
    }
    return previous[second.length];
}


// Main - site is voice-commands' directory URL
export async function main(args, site = SITE) {
    const option = (name, fallback) => Number(args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback);
    const [wordsPath, outputs] = args.filter((arg) => !arg.startsWith('--'));
    const words = parseWords(await modelFile(wordsPath));
    let decoder = new Decoder(words);
    if (args.includes('--site')) {
        const {expect} = await siteCommands(site);
        decoder = new Decoder(addWords(words, expect.words));
        decoder.expect(expect, ...(args.some((arg) => arg.startsWith('--phrase-weight=')) ? [option('phrase-weight')] : []));
    }
    const index = JSON.parse(readFileSync(`${outputs}.json`, 'utf8'));
    const bytes = readFileSync(`${outputs}.bin`);
    const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    const options = Object.fromEntries(
        [['beam', 'beam'], ['lmWeight', 'lm-weight'], ['wordBonus', 'word-bonus'], ['blankPenalty', 'blank-penalty']]
        .filter(([, name]) => args.some((arg) => arg.startsWith(`--${name}=`))).map(([key, name]) => [key, option(name)]));
    const limit = option('limit', index.length);
    const known = new Set(decoder.words);
    let errors = 0;
    let total = 0;
    let unknown = 0;
    let offset = 0;
    const examples = [];
    const started = performance.now();
    for (const [ix, clip] of index.entries()) {
        const logProbs = all.subarray(offset, offset + clip.frames * 40);
        offset += clip.frames * 40;
        if (ix % Math.max(1, Math.floor(index.length / limit)) !== 0) {
            continue;
        }
        const reference = clip.text.split(' ');
        const heard = decoder.decode(logProbs, options);
        const clipErrors = editDistance(heard, reference);
        errors += clipErrors;
        total += reference.length;
        unknown += reference.filter((word) => !known.has(word)).length;
        if (examples.length < option('examples', 0)) {
            examples.push(`  ${clipErrors}/${reference.length} ref ${clip.text}\n       hyp ${heard.join(' ')}`);
        }
    }
    console.log(`WER ${(100 * errors / total).toFixed(1)}% (${total} words, ${(100 * unknown / total).toFixed(1)}% not in the word list) ` +
        `options ${JSON.stringify(options)} - ${((performance.now() - started) / 1000).toFixed(0)} s`);
    if (examples.length > 0) {
        console.log(examples.join('\n'));
    }
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
