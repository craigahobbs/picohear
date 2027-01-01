// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The test sets - speech from voices the training never hears, as 16 kHz WAV files with their phones (PicoVox's G2P, as
// tools/corpus.js labels the training speech):
//
// - general: held-out corpus sentences (the speech's "val" sentences), spoken by eight macOS voices (say - macOS only)
// - commands: voice-commands' bank dev phrases (its commands', and its "none" phrases - not commands), spoken by the same
//   voices (as its validator has them say it)
// - commands-dev: the same phrases spoken by eight other macOS voices, for choosing the decoder's command settings (the
//   phrases' weight) - the test sets choose nothing
// - everyday, and everyday-dev: everyday sentences (train/data/everyday.json - messages, reminders, questions; a person's
//   dictation, which the books aren't), every other one, each set spoken by its own natural voices: macOS's (not its
//   robotic ones - Eddy, Flo, and their like), and the voices Phonon and Kokoro hold out of the training
// - contributed, and contributed-dev: the same of sentences people wrote - Common Voice's volunteers' (CC0 -
//   train/data/contributed.json), as a language model wrote everyday's
// (macOS's voices only measure - their license is for personal, non-commercial use, so the training never hears one)
// - human: people - LibriSpeech's test-clean, 40 people reading (CC BY 4.0, https://www.openslr.org/12), its FLAC
//   converted by afconvert (macOS only)
//
//     node tools/testset.js <sentences.jsonl> <out directory>
//
// The manifest, <out directory>/clips.jsonl - each line {"path", "set", "voice", "text", "phones"}

import * as librispeech from './librispeech.js';
import {existsSync, mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {SITE} from './site.js';
import {createHash} from 'node:crypto';
import {dirname} from 'node:path';
import kokoro from './voices/kokoro.js';
import phonon from './voices/phonon.js';
import process from 'node:process';

const VOICES = [
    'Samantha (English (US))', 'Daniel (English (UK))', 'Karen', 'Moira (English (Ireland))', 'Aman (English (India))',
    'Tessa', 'Reed (English (US))', 'Grandma (English (UK))'
];
const DEV_VOICES = [
    'Eddy (English (US))', 'Flo (English (UK))', 'Grandpa (English (US))', 'Rocko (English (UK))', 'Sandy (English (US))',
    'Shelley (English (UK))', 'Rishi (English (India))', 'Tara (English (India))'
];
const SENTENCES_VOICES = {'say': VOICES.slice(0, 6), 'phonon': ['Teddy'], 'kokoro': ['bf_isabella']};
const SENTENCES_DEV_VOICES = {'say': DEV_VOICES.slice(6), 'phonon': ['Bryony'], 'kokoro': ['am_michael']};
const SENTENCES = Object.fromEntries(['everyday', 'contributed'].map(
    (name) => [name, JSON.parse(readFileSync(new URL(`../train/data/${name}.json`, import.meta.url), 'utf8'))]
));
const voiceName = (voice) => voice.replace(/[^A-Za-z]+/g, '-').replace(/-$/, '');


// Speak a text with a macOS voice to a 16 kHz WAV file (60 s timeout, 3 tries - say can hang)
async function say(voice, text, path, run) {
    for (let attempt = 1; ; attempt += 1) {
        try {
            await run('say', ['-v', voice, '-o', `${path}.tmp.wav`, '--data-format=LEI16@16000', text], 60000);
            renameSync(`${path}.tmp.wav`, path);
            break;
        } catch (error) {
            if (attempt === 3) {
                throw error;
            }
        }
    }
}


// Main - source is tools/librispeech.js, site voice-commands' directory URL, written the everyday and contributed sentences,
// and engines their voice sources (tools/voices/)
export async function main([sentencesPath, outDir], source = librispeech, site = SITE, written = SENTENCES, engines = [phonon, kokoro]) {
    const clips = [];

    // General: 150 held-out sentences (as tools/speech.js holds them out - all of them, if there are fewer) of 4 to 16 words,
    // each voice a different set
    const heldOut = readFileSync(sentencesPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
        .filter((sentence) => parseInt(sentence.id.slice(0, 4), 16) % 50 === 0)
        .filter((sentence) => sentence.text.split(' ').length >= 4 && sentence.text.split(' ').length <= 16)
        .sort((first, second) => (first.id < second.id ? -1 : 1));
    for (const [voiceIndex, voice] of VOICES.entries()) {
        for (let ix = 0; ix < Math.min(150, heldOut.length); ix += 1) {
            const sentence = heldOut[(voiceIndex * 150 + ix) % heldOut.length];
            const speak = `${sentence.text.charAt(0).toUpperCase()}${sentence.text.slice(1)}.`;
            clips.push({
                'path': `general/${voiceName(voice)}/${sentence.id}.wav`, 'set': 'general', voice, speak, 'text': sentence.text,
                'phones': sentence.phones
            });
        }
    }

    // Commands and commands-dev: the bank's dev phrases, each set's voices
    const bank = JSON.parse(readFileSync(new URL('test/bank-dev.json', site), 'utf8'));
    const phrases = [...new Set([...Object.values(bank.commands).flat(), ...(bank.none ?? [])].map(
        (phrase) => (typeof phrase === 'string' ? phrase : phrase.phrase)
    ))];
    for (const [set, voices] of [['commands', VOICES], ['commands-dev', DEV_VOICES]]) {
        for (const voice of voices) {
            for (const phrase of phrases) {
                const hash = createHash('sha256').update(phrase).digest('hex').slice(0, 16);
                clips.push({'path': `${set}/${voiceName(voice)}/${hash}.wav`, set, voice, 'speak': phrase, ...source.label(phrase)});
            }
        }
    }

    // Everyday, contributed, and their dev sets: every other sentence, each set's voices
    for (const [name, ix, sentence] of Object.entries(written).flatMap(([set, list]) => list.map((text, index) => [set, index, text]))) {
        const [set, voices] = ix % 2 === 0 ? [`${name}-dev`, SENTENCES_DEV_VOICES] : [name, SENTENCES_VOICES];
        const hash = createHash('sha256').update(sentence).digest('hex').slice(0, 16);
        for (const voice of voices.say) {
            clips.push({'path': `${set}/${voiceName(voice)}/${hash}.wav`, set, voice, 'speak': sentence, ...source.label(sentence)});
        }
        for (const engine of engines) {
            for (const voice of voices[engine.engine]) {
                const path = `${set}/${voice}/${hash}.wav`;
                const {text, phones} = source.label(sentence);
                const said = engine.pronounce?.(text) ?? {phones, 'speak': sentence};
                clips.push({path, set, voice, text, ...said, engine, 'file': `${outDir}/${path}`, 'rate': 1});
            }
        }
    }

    // Human: LibriSpeech's test-clean utterances
    for (const {speaker, id, flac, text} of await source.utterances('test-clean')) {
        clips.push({'path': `human/${speaker}/${id}.wav`, 'set': 'human', 'voice': `librispeech-${speaker}`, flac, ...source.label(text)});
    }

    // Speak or convert the missing clips, eight at a time
    const missing = clips.filter((clip) => !existsSync(`${outDir}/${clip.path}`));
    console.log(`${clips.length} clips, ${missing.length} to make`);
    for (const directory of new Set(missing.map(({path}) => dirname(path)))) {
        mkdirSync(`${outDir}/${directory}`, {'recursive': true});
    }
    for (const engine of engines) {
        await engine.speak(missing.filter((clip) => clip.engine === engine), () => {}, `${dirname(sentencesPath)}/speech`);
    }
    const queue = missing.filter((clip) => clip.engine === undefined);
    await Promise.all(Array.from({'length': 8}, async () => {
        while (queue.length > 0) {
            const clip = queue.shift();
            const path = `${outDir}/${clip.path}`;
            if (clip.flac !== undefined) {
                await source.convert(clip.flac, path);
            } else {
                await say(clip.voice, clip.speak, path, source.run);
            }
        }
    }));
    const lines = clips.map(({path, set, voice, text, phones}) => JSON.stringify({path, set, voice, text, phones}));
    writeFileSync(`${outDir}/clips.jsonl`, `${lines.join('\n')}\n`);
    const counts = {};
    for (const {set} of clips) {
        counts[set] = (counts[set] ?? 0) + 1;
    }
    console.log(`${outDir}/clips.jsonl: ${Object.entries(counts).map(([set, count]) => `${set} ${count}`).join(', ')}`);
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
