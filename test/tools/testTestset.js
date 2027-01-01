// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {logged, runTool, tempDir, textHash, writeSite} from '../helpers.js';
import {mkdirSync, readFileSync, readdirSync, writeFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
import {main} from '../../tools/testset.js';
import test from 'node:test';


// The macOS voices, by their directories' names
const VOICES = {
    'Samantha-English-US': 'Samantha (English (US))', 'Daniel-English-UK': 'Daniel (English (UK))', 'Karen': 'Karen',
    'Moira-English-Ireland': 'Moira (English (Ireland))', 'Aman-English-India': 'Aman (English (India))', 'Tessa': 'Tessa',
    'Reed-English-US': 'Reed (English (US))', 'Grandma-English-UK': 'Grandma (English (UK))'
};
const DEV_VOICES = {
    'Eddy-English-US': 'Eddy (English (US))', 'Flo-English-UK': 'Flo (English (UK))', 'Grandpa-English-US': 'Grandpa (English (US))',
    'Rocko-English-UK': 'Rocko (English (UK))', 'Sandy-English-US': 'Sandy (English (US))', 'Shelley-English-UK': 'Shelley (English (UK))',
    'Rishi-English-India': 'Rishi (English (India))', 'Tara-English-India': 'Tara (English (India))'
};

// The sentences, in no order - 300 held out (their IDs' first four digits a multiple of 50); and one that isn't, and two
// held out that are too short and too long
const sentence = (number, text) => ({'id': `${number.toString(16).padStart(4, '0')}aaaaaaaaaaaa`, text, 'phones': `phones ${number}`});
const HELD_OUT = Array.from({'length': 300}, (_unused, ix) => sentence(50 * (ix + 1), `the cat sat down${' again'.repeat(ix % 13)}`));
const SENTENCES = [
    sentence(1, 'the cat is a cat'), sentence(0, 'a cat sat'), sentence(20000, 'cat '.repeat(17).trim()),
    ...HELD_OUT.slice(150).toReversed(), ...HELD_OUT.slice(0, 150)
];

// The bank's dev phrases - "a cat" twice
const BANK = {'commands': {'pet': ['a cat', {'phrase': 'my dog', 'context': 'home'}], 'other': ['a cat']}, 'none': ['no']};
const PHRASES = ['a cat', 'my dog', 'no'];
const UTTERANCES = [{'speaker': '61', 'id': '61-70968-0000', 'flac': '/speech/61-70968-0000.flac', 'text': 'he began'}];


// Write the sentences and the site - the arguments (the test sets, to <dir>/test) and the site's URL
function writeFiles(dir, bank = BANK, sentences = SENTENCES) {
    writeFileSync(`${dir}/sentences.jsonl`, `${sentences.map((line) => JSON.stringify(line)).join('\n')}\n`);
    return [[`${dir}/sentences.jsonl`, `${dir}/test`], writeSite(`${dir}/site`, {'commands': [], 'expect': {}, bank})];
}


// A tools/librispeech.js - its commands (say's) write what's said, by who, and its conversions the FLAC's path; the first
// failures commands fail
function source(failures = 0) {
    const commands = [];
    return {
        commands,
        'utterances': (subset) => Promise.resolve({'test-clean': UTTERANCES}[subset]),
        'label': (text) => ({text, 'phones': `the phones of ${text}`}),
        'convert': (flac, path) => Promise.resolve(writeFileSync(path, flac)),
        'run': (command, args, timeout) => {
            commands.push([command, args, timeout]);
            if (commands.length <= failures) {
                return Promise.reject(new Error(`say failed (${commands.length})`));
            }
            const [, voice, , path, , text] = args;
            return Promise.resolve(writeFileSync(path, `${voice}: ${text}`));
        }
    };
}


// The manifest's clips
const readClips = (dir) => readFileSync(`${dir}/test/clips.jsonl`, 'utf8').trimEnd().split('\n').map((line) => JSON.parse(line));


test('testset', async (context) => {
    const dir = tempDir(context);
    const [args, site] = writeFiles(dir);
    const output = logged(context);

    // Tessa's "no" was said before
    mkdirSync(`${dir}/test/commands/Tessa`, {'recursive': true});
    writeFileSync(`${dir}/test/commands/Tessa/${textHash('no')}.wav`, 'the no before');
    await main(args, source(), site, {});
    assert.deepEqual(output, [
        '1249 clips, 1248 to make',
        `${dir}/test/clips.jsonl: general 1200, commands 24, commands-dev 24, human 1`
    ]);

    // General - each voice says the next 150 held-out sentences, by their IDs
    const clips = readClips(dir);
    const read = (path) => readFileSync(`${dir}/test/${path}`, 'utf8');
    const general = clips.filter(({set}) => set === 'general');
    assert.deepEqual(general, Object.entries(VOICES).flatMap(([name, voice], voiceIndex) => (
        HELD_OUT.slice(150 * (voiceIndex % 2), 150 * (voiceIndex % 2 + 1)).map(({id, text, phones}) => (
            {'path': `general/${name}/${id}.wav`, 'set': 'general', voice, text, phones}
        ))
    )));
    assert.equal(read(`general/Aman-English-India/${HELD_OUT[0].id}.wav`), 'Aman (English (India)): The cat sat down.');

    // Commands and commands-dev - each set's voices' phrases, spoken - the one said before kept
    const command = (set, name, voice, phrase) => (
        {'path': `${set}/${name}/${textHash(phrase)}.wav`, set, voice, 'text': phrase, 'phones': `the phones of ${phrase}`}
    );
    for (const [commandSet, voices] of [['commands', VOICES], ['commands-dev', DEV_VOICES]]) {
        assert.deepEqual(clips.filter(({set}) => set === commandSet), Object.entries(voices).flatMap(
            ([name, voice]) => PHRASES.map((phrase) => command(commandSet, name, voice, phrase))
        ));
    }
    assert.equal(read(`commands/Karen/${textHash('a cat')}.wav`), 'Karen: a cat');
    assert.equal(read(`commands/Tessa/${textHash('no')}.wav`), 'the no before');
    assert.equal(read(`commands-dev/Tara-English-India/${textHash('my dog')}.wav`), 'Tara (English (India)): my dog');

    // Human - converted
    assert.deepEqual(clips.filter(({set}) => set === 'human'), [{
        'path': 'human/61/61-70968-0000.wav', 'set': 'human', 'voice': 'librispeech-61', 'text': 'he began',
        'phones': 'the phones of he began'
    }]);
    assert.equal(read('human/61/61-70968-0000.wav'), '/speech/61-70968-0000.flac');

    // Made again, nothing is made
    const again = source();
    await main(args, again, site, {});
    assert.equal(output[2], '1249 clips, 0 to make');
    assert.deepEqual(again.commands, []);
    assert.deepEqual(readClips(dir), clips);
});


test('testset, everyday', async (context) => {
    const dir = tempDir(context);
    const [args, site] = writeFiles(dir, {'commands': {}}, [sentence(1, 'the cat is a cat')]);
    const output = logged(context);

    // The engines' clips - one says words, and one their phonemes
    const spoken = [];
    const engine = (name, pronounce) => ({
        'engine': name,
        pronounce,
        'speak': (clips, progress, outDir) => {
            for (const {file, voice, rate, speak} of clips) {
                writeFileSync(file, `${voice}: ${speak}`);
                spoken.push([name, voice, rate, outDir]);
                progress();
            }
            return Promise.resolve();
        }
    });
    const engines = [engine('phonon'), engine('kokoro', (text) => ({'phones': `phonemes' ${text}`, 'speak': `/${text}/`}))];
    await main(args, source(), site, {'everyday': ['Call me.', 'Where are you?', 'On my way.'], 'contributed': ['It rained.']}, engines);
    assert.equal(output[1], `${dir}/test/clips.jsonl: everyday-dev 8, everyday 8, contributed-dev 4, human 1`);

    // Every other sentence is everyday-dev's, each in its set's voices
    const clips = readClips(dir).filter(({set}) => set !== 'human');
    const said = (set, name) => clips.filter((clip) => clip.set === set && clip.voice === name)
        .map(({path, text, phones}) => [text, phones, readFileSync(`${dir}/test/${path}`, 'utf8')]);
    assert.deepEqual(said('everyday-dev', 'Rishi (English (India))'), [
        ['Call me.', 'the phones of Call me.', 'Rishi (English (India)): Call me.'],
        ['On my way.', 'the phones of On my way.', 'Rishi (English (India)): On my way.']
    ]);
    assert.deepEqual(said('everyday-dev', 'Bryony')[0], ['Call me.', 'the phones of Call me.', 'Bryony: Call me.']);
    assert.deepEqual(said('everyday-dev', 'am_michael')[0], ['Call me.', "phonemes' Call me.", 'am_michael: /Call me./']);
    assert.deepEqual([...new Set(clips.filter(({set}) => set === 'everyday').map(({voice}) => voice))], [
        ...Object.values(VOICES).slice(0, 6), 'Teddy', 'bf_isabella'
    ]);

    // The engines' models are the speech's
    assert.deepEqual(spoken.slice(0, 2), [['phonon', 'Bryony', 1, `${dir}/speech`], ['phonon', 'Teddy', 1, `${dir}/speech`]]);
    assert.equal(spoken.length, 8);
});


test('testset, few held-out sentences', async (context) => {
    // Each voice says each of them once
    const dir = tempDir(context);
    const [args, site] = writeFiles(dir, {'commands': {}}, HELD_OUT.slice(0, 3));
    logged(context);
    const say = source();
    await main(args, say, site, {});
    const clips = readClips(dir).filter(({set}) => set === 'general');
    assert.deepEqual(clips.map(({path}) => path).sort(), Object.keys(VOICES).flatMap(
        (name) => HELD_OUT.slice(0, 3).map(({id}) => `general/${name}/${id}.wav`)
    ).sort());
    assert.equal(say.commands.length, clips.length);
});


test('testset, a voice that hangs', async (context) => {
    const dir = tempDir(context);
    const [args, site] = writeFiles(dir, {'commands': {}});
    logged(context);

    // The first two fail, and are said again
    const say = source(2);
    await main(args, say, site, {});
    assert.equal(say.commands.length, 1202);
    const path = `${dir}/test/general/Samantha-English-US/0032aaaaaaaaaaaa.wav`;
    assert.deepEqual(say.commands[0], [
        'say', ['-v', 'Samantha (English (US))', '-o', `${path}.tmp.wav`, '--data-format=LEI16@16000', 'The cat sat down.'], 60000
    ]);
    assert.deepEqual(
        readdirSync(`${dir}/test/general/Samantha-English-US`).sort(), HELD_OUT.slice(0, 150).map(({id}) => `${id}.wav`)
    );
    assert.equal(readClips(dir).length, 1201);
});


test('testset, a voice that fails', async (context) => {
    const dir = tempDir(context);
    const [args, site] = writeFiles(dir);
    logged(context);
    await assert.rejects(main(args, source(Infinity), site, {}), /^Error: say failed \(\d+\)$/);
    assert.deepEqual(readdirSync(`${dir}/test/general/Samantha-English-US`), []);
});


test('testset, the command line', async (context) => {
    const dir = tempDir(context);
    const [args, site] = writeFiles(dir);
    const result = await runTool('testset.js', args, {
        './site.js': `export const SITE = new URL('${site}');`,
        './librispeech.js': `
            import {writeFileSync} from 'node:fs';
            export const utterances = async () => (${JSON.stringify(UTTERANCES)});
            export const label = (text) => ({text, 'phones': ''});
            export const convert = async (flac, path) => writeFileSync(path, flac);
            export const run = async (command, args) => writeFileSync(args[3], args[5]);
        `,
        './voices/phonon.js': "export default {'engine': 'phonon', 'speak': async () => {}};",
        './voices/kokoro.js': "export default {'engine': 'kokoro', 'speak': async () => {}};"
    });

    // The everyday sentences are 408, and the contributed ones 400 - half of each by four voices, and half by eight
    assert.deepEqual(result, {
        'status': 0,
        'stdout': `6097 clips, 6097 to make\n${dir}/test/clips.jsonl: general 1200, commands 24, commands-dev 24, everyday-dev 816, ` +
            'everyday 1632, contributed-dev 800, contributed 1600, human 1\n',
        'stderr': ''
    });
    assert.equal(readClips(dir).length, 6097);
});
