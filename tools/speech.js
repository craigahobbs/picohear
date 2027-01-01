// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The training speech: the corpus's sentences (tools/corpus.js) spoken by the voice sources (tools/voices/) - Phonon,
// PicoVox, and Kokoro - as 16 kHz mono WAV files, each clip a different sentence. Only voices whose licenses let a model
// trained on them be MIT - not macOS's (personal, non-commercial use). A source's held-out voices are for validation on
// voices the training never hears. Resumable: a clip already spoken is kept.
//
//     node tools/speech.js <sentences.jsonl> <out directory> [<everyday sentences.jsonl>] [--<engine>=<clips a voice>]
//         [--fragments=<clips a voice>] [--fillers=<clips a voice>] [--replies=<clips a voice>] [--everyday=<clips a voice>]
//
// Fragments are short utterances - one to four words of a training sentence, as a command is short. Fillers are the filler
// sounds (tools/fillers.js - the books have few), half of them alone and half before a fragment. Replies are what people
// say alone in conversation ("yes", "okay" - in the books, only within sentences). Everyday clips are everyday sentences
// (tools/everyday.js), each clip a different one.
//
// A voice source is a module whose default export has:
//   engine - its name (the clips' engine, and their directory)
//   voices - its voices' names; heldOut - the set of those held out
//   clips - the clips a voice, by default (--<engine>=<count>)
//   clip(rng) - optional: a clip's style and rate ({style, rate} - by default null and 1), from a random number generator
//   pronounce(text) - optional: a clip's words as said ({phones, speak}) - by default its sentence's phones, and the
//     sentence (capitalized, with a period)
//   speak(clips, progress, outDir) - speak the clips (each clip's voice, style, rate, and speak), writing each clip's
//     file (16 kHz mono WAV) and calling progress() after each
// Its license must let a model trained on its speech be MIT. Add or swap a source in SOURCES - a source added after
// the others keeps their clips (and their files) as they are.
//
// The manifest, <out directory>/clips.jsonl - each line {"path", "id", "engine", "voice", "style", "split", "seconds",
// "text", "phones"}: split is "train", "val" (held-out sentences, heard voices), or "val-voice" (held-out voices)

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {FILLERS} from './fillers.js';
import {createHash} from 'node:crypto';
import kokoro from './voices/kokoro.js';
import {label} from './librispeech.js';
import phonon from './voices/phonon.js';
import picovox from './voices/picovox.js';
import process from 'node:process';


const SOURCES = [phonon, picovox, kokoro];
const SAMPLE_RATE = 16000;
const REPLIES = [
    'yes', 'no', 'yeah', 'okay', 'sure', 'maybe', 'please', 'thanks', 'thank you', 'cheers', 'hello', 'hi', 'goodbye', 'bye', 'right',
    'all right', 'wait', 'stop', 'sorry', 'what', 'why', 'who', 'how', 'when', 'where', 'nope', 'yep', 'fine', 'good', 'great', 'never',
    'again', 'now', 'of course', 'i see', 'never mind'
];


// A deterministic random number generator (mulberry32) - a clip's style and rate are its index's
function random(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let value = Math.imul(state ^ (state >>> 15), state | 1);
        value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
        return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
}


// Main - the clips spoken by the voice sources
export async function main(args, sources = SOURCES) {
    const option = (name, fallback) => Number(args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback);
    const [sentencesPath, outDir, everydayPath] = args.filter((arg) => !arg.startsWith('--'));
    const fragmentCount = option('fragments', 0);
    const fillerCount = option('fillers', 0);
    const replyCount = option('replies', 0);
    const everydayCount = option('everyday', 0);

    // The sentences, in a fixed shuffled order (by id); 2% are held out (val) - a clip's sentence is its own
    const readSentences = (path) => readFileSync(path, 'utf8').trim().split('\n').map((line) => JSON.parse(line)).
        sort((first, second) => (first.id < second.id ? -1 : 1));
    const isHeldOut = (sentence) => parseInt(sentence.id.slice(0, 4), 16) % 50 === 0;
    const sentences = readSentences(sentencesPath);
    const heldOut = sentences.filter(isHeldOut);
    const training = sentences.filter((sentence) => !isHeldOut(sentence));
    let trainNext = 0;
    let valNext = 0;
    const clips = [];
    const paths = new Set();
    const addClip = (source, voice, split, {id, text, phones}, prefix = '') => {
        const {style = null, rate = 1} = source.clip?.(random(clips.length + 1)) ?? {};
        const name = style === null ? voice.replace(/[^A-Za-z]+/g, '-') : `${voice}-${style}`;
        const path = `${source.engine}/${name}/${prefix}${id}.wav`;
        if (!paths.has(path)) {
            paths.add(path);
            const said = source.pronounce?.(text) ?? {phones, 'speak': `${text.charAt(0).toUpperCase()}${text.slice(1)}.`};
            clips.push({path, id, 'engine': source.engine, voice, style, rate, split, text, ...said, source});
        }
    };
    for (const source of sources) {
        const count = option(source.engine, source.clips);
        for (const voice of source.voices) {
            const held = source.heldOut.has(voice);
            for (let ix = 0; ix < (held ? Math.min(100, count) : count); ix += 1) {
                const split = held ? 'val-voice' : (ix % 20 === 19 ? 'val' : 'train');
                const sentence = split === 'train' ? training[trainNext++ % training.length] : heldOut[valNext++ % heldOut.length];
                addClip(source, voice, split, sentence);
            }
        }
    }

    // The short clips, by each voice that isn't held out - the next training sentence's fragments, the fillers, the replies, and
    // the everyday sentences
    const contentId = (content) => createHash('sha256').update(content).digest('hex').slice(0, 16);
    const nextFragment = () => {
        const sentence = training[trainNext++ % training.length];
        const rng = random(parseInt(sentence.id.slice(0, 8), 16));
        const words = sentence.text.split(' ');
        const count = Math.min(words.length, 1 + Math.floor(4 * rng()));
        const start = Math.floor(rng() * (words.length - count + 1));
        return {
            'text': words.slice(start, start + count).join(' '),
            'phones': sentence.phones.split(' | ').slice(start, start + count).join(' | ')
        };
    };
    const fillers = [...FILLERS, 'uh huh'].map(label);
    const nextFiller = (ix) => {
        const filler = fillers[(ix >> 1) % fillers.length];
        if (ix % 2 === 0) {
            return filler;
        }
        const {text, phones} = nextFragment();
        return {'text': `${filler.text} ${text}`, 'phones': `${filler.phones} | ${phones}`};
    };
    const replies = REPLIES.map(label);
    const heardVoices = sources.flatMap((source) =>
        source.voices.filter((voice) => !source.heldOut.has(voice)).map((voice) => [source, voice]));
    const addShortClips = (count, prefix, nextClip, content) => {
        for (let ix = 0; ix < count; ix += 1) {
            for (const [source, voice] of heardVoices) {
                const clip = nextClip(ix);
                addClip(source, voice, ix % 20 === 19 ? 'val' : 'train', {...clip, 'id': contentId(content(ix, clip.text))}, prefix);
            }
        }
    };
    addShortClips(fragmentCount, 'f-', nextFragment, (_ix, text) => text);
    addShortClips(fillerCount, 'h-', nextFiller, (ix, text) => `${ix} ${text}`);
    addShortClips(replyCount, 'r-', (ix) => replies[ix % replies.length], (ix, text) => `${ix} ${text}`);
    if (everydayCount > 0) {
        const everyday = readSentences(everydayPath).filter((sentence) => !isHeldOut(sentence));
        let everydayNext = 0;
        addShortClips(everydayCount, 'e-', () => everyday[everydayNext++ % everyday.length], (_ix, text) => text);
    }

    for (const clip of clips) {
        clip.file = `${outDir}/${clip.path}`;
        mkdirSync(clip.file.slice(0, clip.file.lastIndexOf('/')), {'recursive': true});
    }
    const missing = clips.filter((clip) => !existsSync(clip.file));
    console.log(`${clips.length} clips, ${missing.length} to speak`);

    // Each source speaks its clips, at once
    const started = performance.now();
    let done = 0;
    const progress = () => {
        done += 1;
        if (done % 500 === 0) {
            console.log(`  ${done} of ${missing.length} (${((performance.now() - started) / 60000).toFixed(1)} min)`);
        }
    };
    await Promise.all(sources.map((source) => source.speak(missing.filter((clip) => clip.source === source), progress, outDir)));

    // The manifest - each clip's duration from its file
    const seconds = new Map();
    const lines = clips.map(({file, 'speak': _speak, 'source': _source, rate, ...clip}) => {
        seconds.set(clip.path, (readFileSync(file).length - 44) / 2 / SAMPLE_RATE);
        return JSON.stringify({...clip, 'rate': Number(rate.toFixed(3)), 'seconds': Number(seconds.get(clip.path).toFixed(3))});
    });
    writeFileSync(`${outDir}/clips.jsonl`, `${lines.join('\n')}\n`);
    const hours = (split) => clips.filter((clip) => clip.split === split).reduce((total, clip) => total + seconds.get(clip.path), 0) / 3600;
    console.log(`${outDir}/clips.jsonl: train ${hours('train').toFixed(1)} h, val ${hours('val').toFixed(1)} h, ` +
        `val-voice ${hours('val-voice').toFixed(1)} h`);
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
