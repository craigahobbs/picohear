// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// How often the text finds the right command: the decoder's text of each spoken command case (a model's saved outputs
// for the test set's commands - python -m picohear_train.outputs), written (numbers as digits), matched by
// voice-commands' text matcher (../voice-commands - its bank site's commands.json and dev cases, test/bank-dev.json) in
// the case's context, its slot values checked
//
//     node tools/commands.js <words.bin> <outputs prefix> [--phrases=<phrases.jsonl>] [--phrase-weight=0.5] [--beam=64]
//         [--lm-weight=0.8] [--word-bonus=2] [--failures=<count>]

import {Decoder} from '../lib/decoder.js';
import {parseWords} from '../lib/words.js';
import {createHash} from 'node:crypto';
import process from 'node:process';
import {readFileSync} from 'node:fs';
import {writtenText} from '../lib/numbers.js';

const site = new URL('../../voice-commands/', import.meta.url);
const {CommandChooser} = await import(new URL('lib/chooser.js', site));
const {Tokenizer, compileCommands} = await import(new URL('build/compileCommands.mjs', site));


// Main
const args = process.argv.slice(2);
const option = (name, fallback) => args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback;
const [wordsPath, outputs] = args.filter((arg) => !arg.startsWith('--'));
const decoder = new Decoder(parseWords(readFileSync(wordsPath)));
if (option('phrases') !== undefined) {
    decoder.expect(readFileSync(option('phrases'), 'utf8').trim().split('\n').map((line) => JSON.parse(line).text), Number(option('phrase-weight', 0.5)));
}
const options = {'beam': Number(option('beam', 64)), 'lmWeight': Number(option('lm-weight', 0.8)), 'wordBonus': Number(option('word-bonus', 2))};

// The site's matcher, and its dev cases by their phrase's hash (the test set's clip names)
const tree = JSON.parse(readFileSync(new URL('commands.json', site), 'utf8'));
const compiled = compileCommands(tree, new Tokenizer(JSON.parse(readFileSync(new URL('build/download/tokenizer.json', site), 'utf8'))), 1);
const chooser = new CommandChooser(compiled);
const cases = new Map();
for (const [id, phrases] of Object.entries(JSON.parse(readFileSync(new URL('test/bank-dev.json', site), 'utf8')).commands)) {
    for (const phrase of phrases) {
        const item = typeof phrase === 'string' ? {phrase, 'expect': id} : {...phrase, 'expect': id};
        const hash = createHash('sha256').update(item.phrase).digest('hex').slice(0, 16);
        cases.set(hash, [...(cases.get(hash) ?? []), item]);
    }
}
const parentOf = (id) => compiled.commands.find((command) => command.id === id)?.parent ?? null;

// Decode and match each clip's cases
const index = JSON.parse(readFileSync(`${outputs}.json`, 'utf8'));
const bytes = readFileSync(`${outputs}.bin`);
const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
const tally = {'correct': 0, 'wrong': 0, 'missed': 0};
const failures = [];
let offset = 0;
for (const clip of index) {
    const logProbs = all.subarray(offset, offset + clip.frames * 40);
    offset += clip.frames * 40;
    const text = writtenText(decoder.decode(logProbs, options).join(' '));
    for (const item of cases.get(clip.path.split('/').pop().replace('.wav', '')) ?? []) {
        chooser.setContext(item.context ?? parentOf(item.expect), item.question ?? null);
        const match = chooser.matchText(text);
        const correct = match?.id === item.expect && Object.entries(item.values ?? {}).every(([name, value]) => match.values?.[name] === value);
        const outcome = correct ? 'correct' : match === null ? 'missed' : 'wrong';
        tally[outcome] += 1;
        if (!correct && failures.length < Number(option('failures', 0))) {
            failures.push(`  ${outcome.padEnd(6)} "${item.phrase}" (${item.expect}) heard "${text}"${match === null ? '' : ` - ${match.id}`}`);
        }
    }
}
const total = tally.correct + tally.wrong + tally.missed;
const percent = (count) => `${(100 * count / total).toFixed(1)}%`;
console.log(`${total} command cases: correct ${percent(tally.correct)}, wrong ${percent(tally.wrong)}, missed ${percent(tally.missed)}`);
if (failures.length > 0) {
    console.log(failures.join('\n'));
}
