// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// How often the text finds the right command: the decoder's text of each spoken command case (a model's saved outputs
// for the test set's commands - tools/hear.js --lead-in, as a page hears them), written (numbers as digits), matched by
// voice-commands' text matcher (../voice-commands - its bank site's commands.json and dev cases, test/bank-dev.json) in
// the case's context, its slot values checked - and how often a "none" case (not a command, said on the home page) acts.
// The decoder expects the site's phrases (its compiler's phrase model), with their share of the language model
// --phrase-weight (0 - none: the plain decoder). The decoder's options default to its own (lib/decoder.js's decode).
//
//     node tools/commands.js <words.bin or lib/models/wordModel.js> <outputs prefix> [--phrase-weight=<weight>] [--beam=<n>]
//         [--lm-weight=<weight>] [--word-bonus=<bonus>] [--blank-penalty=<penalty>] [--failures=<count>]

import {SITE, siteCommands} from './site.js';
import {addWords, parseWords} from '../lib/words.js';
import {Decoder} from '../lib/decoder.js';
import {createHash} from 'node:crypto';
import {modelFile} from './modelModule.js';
import process from 'node:process';
import {readFileSync} from 'node:fs';
import {writtenText} from '../lib/numbers.js';


// Main - site is voice-commands' directory URL
export async function main(args, site = SITE) {
    const option = (name, fallback) => args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback;
    const [wordsPath, outputs] = args.filter((arg) => !arg.startsWith('--'));
    const compiled = await siteCommands(site);
    const words = parseWords(await modelFile(wordsPath));
    let decoder = new Decoder(words);
    if (option('phrase-weight') !== '0') {
        decoder = new Decoder(addWords(words, compiled.expect.words));
        decoder.expect(compiled.expect, ...(option('phrase-weight') === undefined ? [] : [Number(option('phrase-weight'))]));
    }
    const options = Object.fromEntries(
        [['beam', 'beam'], ['lmWeight', 'lm-weight'], ['wordBonus', 'word-bonus'], ['blankPenalty', 'blank-penalty']]
        .filter(([, name]) => args.some((arg) => arg.startsWith(`--${name}=`))).map(([key, name]) => [key, Number(option(name))]));

    // The site's matcher, and its dev cases by their phrase's hash (the test set's clip names)
    const {CommandChooser} = await import(new URL('lib/chooser.js', site));
    const chooser = new CommandChooser(compiled);
    const cases = new Map();
    const bank = JSON.parse(readFileSync(new URL('test/bank-dev.json', site), 'utf8'));
    const items = [
        ...Object.entries(bank.commands).flatMap(([id, phrases]) => phrases.map(
            (phrase) => (typeof phrase === 'string' ? {phrase, 'expect': id} : {...phrase, 'expect': id})
        )),
        ...(bank.none ?? []).map((phrase) => (typeof phrase === 'string' ? {phrase, 'expect': null} : {...phrase, 'expect': null}))
    ];
    for (const item of items) {
        const hash = createHash('sha256').update(item.phrase).digest('hex').slice(0, 16);
        cases.set(hash, [...(cases.get(hash) ?? []), item]);
    }
    const parentOf = (id) => compiled.commands.find((command) => command.id === id)?.parent ?? null;

    // Decode and match each clip's cases
    const index = JSON.parse(readFileSync(`${outputs}.json`, 'utf8'));
    const bytes = readFileSync(`${outputs}.bin`);
    const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    const tally = {'correct': 0, 'wrong': 0, 'missed': 0, 'none': 0, 'acted': 0};
    const failures = [];
    let offset = 0;
    for (const clip of index) {
        const logProbs = all.subarray(offset, offset + clip.frames * 40);
        offset += clip.frames * 40;
        const text = writtenText(decoder.decode(logProbs, options).join(' '));
        for (const item of cases.get(clip.path.split('/').pop().replace('.wav', '')) ?? []) {
            chooser.setContext(item.context ?? parentOf(item.expect), item.question ?? null);
            const match = chooser.matchText(text);
            let outcome;
            if (item.expect === null) {
                tally.none += 1;
                outcome = match === null ? null : 'acted';
            } else {
                const correct = match?.id === item.expect &&
                    Object.entries(item.values ?? {}).every(([name, value]) => match.values?.[name] === value);
                outcome = correct ? 'correct' : match === null ? 'missed' : 'wrong';
            }
            if (outcome !== null) {
                tally[outcome] += 1;
            }
            if (outcome !== null && outcome !== 'correct' && failures.length < Number(option('failures', 0))) {
                const acted = match === null ? '' : ` - ${match.id}`;
                failures.push(`  ${outcome.padEnd(6)} "${item.phrase}" (${item.expect ?? 'none'}) heard "${text}"${acted}`);
            }
        }
    }
    const total = tally.correct + tally.wrong + tally.missed;
    const percent = (count, of) => `${(100 * count / Math.max(of, 1)).toFixed(1)}%`;
    console.log(`${total} command cases: correct ${percent(tally.correct, total)}, wrong ${percent(tally.wrong, total)}, ` +
        `missed ${percent(tally.missed, total)}; ${tally.none} none cases: acted ${percent(tally.acted, tally.none)}`);
    if (failures.length > 0) {
        console.log(failures.join('\n'));
    }
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
