// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The test sets - speech from voices the training never hears, as 16 kHz WAV files with their phones (PicoVox's G2P, as
// tools/corpus.js labels the training speech):
//
// - general: held-out corpus sentences (the speech's "val" sentences), spoken by eight macOS voices (say - macOS only)
// - commands: voice-commands' bank dev phrases (its commands', and its "none" phrases - not commands), from its cache of
//   the same voices' speech (../voice-commands/build/cache - its validator's)
// - commands-dev: the same phrases spoken by eight other macOS voices, for choosing the decoder's command settings (the
//   phrases' weight) - the test sets choose nothing
// (macOS's voices only measure - their license is for personal, non-commercial use, so the training never hears one)
// - human: people - LibriSpeech's test-clean, 40 people reading (CC BY 4.0, https://www.openslr.org/12), its FLAC
//   converted by afconvert (macOS only)
//
//     node tools/testset.js <sentences.jsonl> <out directory>
//
// The manifest, <out directory>/clips.jsonl - each line {"path", "set", "voice", "text", "phones"}

import {convert, label, utterances} from './librispeech.js';
import {existsSync, mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import process from 'node:process';

const VOICES = [
    'Samantha (English (US))', 'Daniel (English (UK))', 'Karen', 'Moira (English (Ireland))', 'Aman (English (India))',
    'Tessa', 'Reed (English (US))', 'Grandma (English (UK))'
];
const DEV_VOICES = [
    'Eddy (English (US))', 'Flo (English (UK))', 'Grandpa (English (US))', 'Rocko (English (UK))', 'Sandy (English (US))',
    'Shelley (English (UK))', 'Rishi (English (India))', 'Tara (English (India))'
];
const voiceName = (voice) => voice.replace(/[^A-Za-z]+/g, '-').replace(/-$/, '');


// Speak a text with a macOS voice to a 16 kHz WAV file (60 s timeout, 3 tries - say can hang)
async function say(voice, text, path) {
    for (let attempt = 1; ; attempt += 1) {
        try {
            await new Promise((resolve, reject) => {
                const args = ['-v', voice, '-o', `${path}.tmp.wav`, '--data-format=LEI16@16000', text];
                execFile('say', args, {'timeout': 60000}, (error) => (error ? reject(error) : resolve()));
            });
            renameSync(`${path}.tmp.wav`, path);
            return;
        } catch (error) {
            if (attempt === 3) {
                throw error;
            }
        }
    }
}


// Main
const [sentencesPath, outDir] = process.argv.slice(2);
const clips = [];

// General: 150 held-out sentences (as tools/speech.js holds them out) of 4 to 16 words, each voice a different set
const heldOut = readFileSync(sentencesPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
    .filter((sentence) => parseInt(sentence.id.slice(0, 4), 16) % 50 === 0)
    .filter((sentence) => sentence.text.split(' ').length >= 4 && sentence.text.split(' ').length <= 16)
    .sort((first, second) => (first.id < second.id ? -1 : 1));
for (const [voiceIndex, voice] of VOICES.entries()) {
    for (let ix = 0; ix < 150; ix += 1) {
        const sentence = heldOut[(voiceIndex * 150 + ix) % heldOut.length];
        const speak = `${sentence.text.charAt(0).toUpperCase()}${sentence.text.slice(1)}.`;
        clips.push({
            'path': `general/${voiceName(voice)}/${sentence.id}.wav`, 'set': 'general', voice, speak, 'text': sentence.text,
            'phones': sentence.phones
        });
    }
}

// Commands: the bank's dev phrases, from voice-commands' cache - a clip already copied is kept (the cache is in its build/,
// which its make clean removes)
const cache = new URL('../../voice-commands/build/cache/', import.meta.url).pathname;
const bank = JSON.parse(readFileSync(new URL('../../voice-commands/test/bank-dev.json', import.meta.url), 'utf8'));
const phrases = [...new Set([...Object.values(bank.commands).flat(), ...(bank.none ?? [])].map(
    (phrase) => (typeof phrase === 'string' ? phrase : phrase.phrase)
))];
for (const voice of VOICES) {
    for (const phrase of phrases) {
        const hash = createHash('sha256').update(phrase).digest('hex').slice(0, 16);
        const source = `${cache}${voice.replace(/[^A-Za-z]+/g, '-')}/${hash}.wav`;
        const path = `commands/${voiceName(voice)}/${hash}.wav`;
        if (existsSync(source) || existsSync(`${outDir}/${path}`)) {
            clips.push({path, 'set': 'commands', voice, source, ...label(phrase)});
        }
    }
}

for (const voice of DEV_VOICES) {
    for (const phrase of phrases) {
        const hash = createHash('sha256').update(phrase).digest('hex').slice(0, 16);
        const path = `commands-dev/${voiceName(voice)}/${hash}.wav`;
        clips.push({path, 'set': 'commands-dev', voice, 'speak': phrase, ...label(phrase)});
    }
}

// Human: LibriSpeech's test-clean utterances
for (const {speaker, id, flac, text} of await utterances('test-clean')) {
    clips.push({'path': `human/${speaker}/${id}.wav`, 'set': 'human', 'voice': `librispeech-${speaker}`, flac, ...label(text)});
}

// Speak, copy, or convert the missing clips, eight at a time
const queue = clips.filter((clip) => !existsSync(`${outDir}/${clip.path}`));
console.log(`${clips.length} clips, ${queue.length} to make`);
await Promise.all(Array.from({'length': 8}, async () => {
    while (queue.length > 0) {
        const clip = queue.shift();
        const path = `${outDir}/${clip.path}`;
        mkdirSync(path.slice(0, path.lastIndexOf('/')), {'recursive': true});
        if (clip.flac !== undefined) {
            await convert(clip.flac, path);
        } else if (clip.source === undefined) {
            await say(clip.voice, clip.speak, path);
        } else {
            writeFileSync(path, readFileSync(clip.source));
        }
    }
}));
const lines = clips.map(({'speak': _speak, 'source': _source, 'flac': _flac, ...clip}) => JSON.stringify(clip));
writeFileSync(`${outDir}/clips.jsonl`, `${lines.join('\n')}\n`);
const count = (set) => clips.filter((clip) => clip.set === set).length;
console.log(`${outDir}/clips.jsonl: general ${count('general')}, commands ${count('commands')}, ` +
    `commands-dev ${count('commands-dev')}, human ${count('human')}`);
