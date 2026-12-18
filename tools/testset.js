// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The test sets - speech from voices the training never hears (macOS's voices, another TTS family), as 16 kHz WAV files
// with their phones (PicoVox's G2P, as tools/corpus.js labels the training speech):
//
// - general: held-out corpus sentences (the speech's "val" sentences), spoken by eight macOS voices (say - macOS only)
// - commands: voice-commands' bank dev phrases, from its cache of the same voices' speech (../voice-commands/test/cache)
//
//     node tools/testset.js <sentences.jsonl> <out directory>
//
// The manifest, <out directory>/clips.jsonl - each line {"path", "set", "voice", "text", "phones"}

import {existsSync, mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {loadG2p} from 'picovox/lib/g2p.js';
import process from 'node:process';
import {setPronouncer, textToPhrases} from 'picovox/lib/lexicon.js';
import {speechText} from 'picovox/lib/sentences.js';

const VOICES = [
    'Samantha (English (US))', 'Daniel (English (UK))', 'Karen', 'Moira (English (Ireland))', 'Aman (English (India))',
    'Tessa', 'Reed (English (US))', 'Grandma (English (UK))'
];
const voiceName = (voice) => voice.replace(/[^A-Za-z]+/g, '-').replace(/-$/, '');
const {g2pModel} = await import('picovox/lib/models/g2pModel.js');
setPronouncer(await loadG2p(g2pModel));


// A text's words and phones, as tools/corpus.js labels them
function label(text) {
    const words = textToPhrases(speechText(text)).flatMap((phrase) => phrase.words);
    return {
        'text': words.map((word) => word.text.toLowerCase()).join(' '),
        'phones': words.map((word) => word.phones.map((phone) => phone.ph).join(' ')).join(' | ')
    };
}


// Speak a text with a macOS voice to a 16 kHz WAV file (60 s timeout, 3 tries - say can hang)
async function say(voice, text, path) {
    for (let attempt = 1; ; attempt += 1) {
        try {
            await new Promise((resolve, reject) => {
                execFile('say', ['-v', voice, '-o', `${path}.tmp.wav`, '--data-format=LEI16@16000', text], {'timeout': 60000}, (error) => (error ? reject(error) : resolve()));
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
        clips.push({'path': `general/${voiceName(voice)}/${sentence.id}.wav`, 'set': 'general', voice, speak, 'text': sentence.text, 'phones': sentence.phones});
    }
}

// Commands: the bank's dev phrases, from voice-commands' cache
const cache = new URL('../../voice-commands/test/cache/', import.meta.url).pathname;
const bank = JSON.parse(readFileSync(new URL('../../voice-commands/test/bank-dev.json', import.meta.url), 'utf8'));
const phrases = [...new Set(Object.values(bank.commands).flat().map((phrase) => (typeof phrase === 'string' ? phrase : phrase.phrase)))];
for (const voice of VOICES) {
    for (const phrase of phrases) {
        const source = `${cache}${voice.replace(/[^A-Za-z]+/g, '-')}/${createHash('sha256').update(phrase).digest('hex').slice(0, 16)}.wav`;
        if (existsSync(source)) {
            clips.push({'path': `commands/${voiceName(voice)}/${createHash('sha256').update(phrase).digest('hex').slice(0, 16)}.wav`, 'set': 'commands', voice, source, ...label(phrase)});
        }
    }
}

// Speak (or copy) the missing clips, eight at a time
const queue = clips.filter((clip) => !existsSync(`${outDir}/${clip.path}`));
console.log(`${clips.length} clips, ${queue.length} to make`);
await Promise.all(Array.from({'length': 8}, async () => {
    while (queue.length > 0) {
        const clip = queue.shift();
        const path = `${outDir}/${clip.path}`;
        mkdirSync(path.slice(0, path.lastIndexOf('/')), {'recursive': true});
        if (clip.source === undefined) {
            await say(clip.voice, clip.speak, path);
        } else {
            writeFileSync(path, readFileSync(clip.source));
        }
    }
}));
writeFileSync(`${outDir}/clips.jsonl`, `${clips.map(({speak, source, ...clip}) => JSON.stringify(clip)).join('\n')}\n`);
const count = (set) => clips.filter((clip) => clip.set === set).length;
console.log(`${outDir}/clips.jsonl: general ${count('general')}, commands ${count('commands')}`);
