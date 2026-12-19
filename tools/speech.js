// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The training speech: the corpus's sentences (tools/corpus.js) spoken by Phonon (a local TTS model, through Ollama's
// speech endpoint), by PicoVox, and by macOS's voices (say - not the test set's), as 16 kHz mono WAV files - each clip a
// different sentence. Two of Phonon's voices are held out, for validation on voices the training never hears.
// Resumable: a clip already spoken is kept.
//
//     node tools/speech.js <sentences.jsonl> <out directory> [--phonon=<clips a voice>] [--picovox=<clips a voice>]
//         [--fragments=<clips a voice>] [--macos=<clips a voice>]
//
// Fragments are short utterances - one to four words of a training sentence, as a command is short.
//
// The manifest, <out directory>/clips.jsonl - each line {"path", "id", "engine", "voice", "style", "split", "seconds",
// "text", "phones"}: split is "train", "val" (held-out sentences, heard voices), or "val-voice" (held-out voices)

import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads';
import {existsSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {Buffer} from 'node:buffer';
import {availableParallelism} from 'node:os';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import process from 'node:process';
import {synthesize} from 'picovox';

// The engines' voices - Phonon's English voices (its standard British and American voices, and its characters), and
// PicoVox's voices and styles
const PHONON_VOICES = [
    'Maeve', 'Freya', 'Pippa', 'Elodie-Rose', 'Imogen', 'Lottie', 'Bryony', 'Alfie', 'Hugh', 'Edwin', 'Spencer', 'Toby',
    'Teddy', 'Zoey', 'Juniper', 'Everly', 'Harper', 'Hadley', 'Delia', 'Easton', 'Micah', 'Trevor', 'Russell', 'Preston',
    'Miles', 'Azgorath', 'Captain Silas Blackwater', 'Fairy Godmother', 'Fennick the Young Elf', 'Grub the Ogre',
    'Master Aldric', 'Morwenna of the Deep', 'Old Mortlake', 'Sir Bramwell', 'The Snow Queen', 'The Thing Under the Stairs',
    'Vyrmathrax the Ancient'
];
const HELD_OUT_VOICES = new Set(['Bryony', 'Teddy']);
const PICOVOX_VOICES = ['male', 'female', 'sarah', 'helen', 'amy', 'kate', 'grace', 'james', 'robert', 'michael', 'david', 'thomas'];
const PICOVOX_STYLES = [
    'neutral', 'neutral', 'neutral', 'dialogue', 'exclaim', 'soft', 'happy', 'sad', 'angry', 'fearful', 'disgusted', 'shouting', 'whisper'
];
// macOS's English voices - its other engines' (Eloquence's and MacinTalk's, and two more of the Indian voices) - none
// of them, nor another locale of one, in the test set (tools/testset.js); not the novelty voices (singing, effects)
const MACOS_VOICES = [
    'Eddy (English (UK))', 'Eddy (English (US))', 'Flo (English (UK))', 'Flo (English (US))', 'Grandpa (English (UK))',
    'Grandpa (English (US))', 'Rocko (English (UK))', 'Rocko (English (US))', 'Sandy (English (UK))', 'Sandy (English (US))',
    'Shelley (English (UK))', 'Shelley (English (US))', 'Rishi (English (India))', 'Tara (English (India))', 'Albert',
    'Fred', 'Junior', 'Kathy', 'Ralph'
];
const SAMPLE_RATE = 16000;


// A deterministic random number generator (mulberry32) - a clip's style and rate are its id's
function random(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let value = Math.imul(state ^ (state >>> 15), state | 1);
        value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
        return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
}


// 16-bit mono WAV bytes
function wavBytes(samples, sampleRate) {
    const bytes = Buffer.alloc(44 + 2 * samples.length);
    bytes.write('RIFF', 0);
    bytes.writeUInt32LE(36 + 2 * samples.length, 4);
    bytes.write('WAVEfmt ', 8);
    bytes.writeUInt32LE(16, 16);
    bytes.writeUInt16LE(1, 20);
    bytes.writeUInt16LE(1, 22);
    bytes.writeUInt32LE(sampleRate, 24);
    bytes.writeUInt32LE(2 * sampleRate, 28);
    bytes.writeUInt16LE(2, 32);
    bytes.writeUInt16LE(16, 34);
    bytes.write('data', 36);
    bytes.writeUInt32LE(2 * samples.length, 40);
    for (let ix = 0; ix < samples.length; ix += 1) {
        bytes.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[ix])) * 32767), 44 + 2 * ix);
    }
    return bytes;
}


// A 16-bit mono WAV's samples (its data chunk to the end - Phonon's streamed WAV has no data size)
function wavSamples(bytes) {
    const sampleRate = bytes.readUInt32LE(24);
    const data = bytes.indexOf('data', 12) + 8;
    const samples = new Float32Array((bytes.length - data) >> 1);
    for (let ix = 0; ix < samples.length; ix += 1) {
        samples[ix] = bytes.readInt16LE(data + 2 * ix) / 32768;
    }
    return {samples, sampleRate};
}


// Resample 24 kHz to 16 kHz - a Hann-windowed sinc, cut off at 7.2 kHz
function resample24to16(samples) {
    const half = 24;
    const cutoff = 7200 / 24000;
    const out = new Float32Array(Math.floor(samples.length * 2 / 3));
    for (let ix = 0; ix < out.length; ix += 1) {
        const center = ix * 1.5;
        let sum = 0;
        for (let tap = Math.ceil(center - half); tap <= Math.floor(center + half); tap += 1) {
            if (tap >= 0 && tap < samples.length) {
                const offset = tap - center;
                const sinc = offset === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * offset) / (Math.PI * offset);
                sum += samples[tap] * sinc * (0.5 + 0.5 * Math.cos(Math.PI * offset / half));
            }
        }
        out[ix] = sum;
    }
    return out;
}


// Speak a clip with Phonon - its 24 kHz speech at 16 kHz
async function phononSpeech(clip) {
    for (let attempt = 1; ; attempt += 1) {
        const response = await fetch('http://localhost:11434/v1/audio/speech', {
            'method': 'POST',
            'body': JSON.stringify({'model': 'phonon', 'voice': clip.voice, 'input': clip.speak})
        });
        if (response.ok) {
            const {samples, sampleRate} = wavSamples(Buffer.from(await response.arrayBuffer()));
            if (sampleRate !== 24000) {
                throw new Error(`Phonon's sample rate is ${sampleRate}, not 24000`);
            }
            return resample24to16(samples);
        }
        if (attempt === 4) {
            throw new Error(`Phonon: HTTP ${response.status} ${await response.text()}`);
        }
        await new Promise((resolve) => {
            setTimeout(resolve, 2000 * attempt);
        });
    }
}


// Speak a clip with a macOS voice (say - 60 s timeout, 3 tries: say can hang) - its 16 kHz samples
async function macosSpeech(clip) {
    for (let attempt = 1; ; attempt += 1) {
        try {
            await new Promise((resolve, reject) => {
                const args = ['-v', clip.voice, '-o', `${clip.file}.tmp.wav`, '--data-format=LEI16@16000', clip.speak];
                execFile('say', args, {'timeout': 60000}, (error) => (error ? reject(error) : resolve()));
            });
            return wavSamples(readFileSync(`${clip.file}.tmp.wav`)).samples;
        } catch (error) {
            if (attempt === 3) {
                throw error;
            }
        }
    }
}


// A worker thread: speak PicoVox clips, and post each one's duration
if (!isMainThread) {
    for (const clip of workerData.clips) {
        const options = {'voice': clip.voice, 'style': clip.style, 'rate': clip.rate, 'sampleRate': SAMPLE_RATE};
        const {samples} = await synthesize(clip.speak, options);
        writeFileSync(clip.file, wavBytes(samples, SAMPLE_RATE));
        parentPort.postMessage({'id': clip.id, 'voice': clip.voice, 'seconds': samples.length / SAMPLE_RATE});
    }
} else {
    const args = process.argv.slice(2);
    const option = (name, fallback) => Number(args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback);
    const [sentencesPath, outDir] = args.filter((arg) => !arg.startsWith('--'));
    const phononCount = option('phonon', 400);
    const picovoxCount = option('picovox', 300);
    const fragmentCount = option('fragments', 0);
    const macosCount = option('macos', 0);

    // The sentences, in a fixed shuffled order (by id); 2% are held out (val) - a clip's sentence is its own
    const sentences = readFileSync(sentencesPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line)).
        sort((first, second) => (first.id < second.id ? -1 : 1));
    const heldOut = sentences.filter((sentence) => parseInt(sentence.id.slice(0, 4), 16) % 50 === 0);
    const training = sentences.filter((sentence) => parseInt(sentence.id.slice(0, 4), 16) % 50 !== 0);
    let trainNext = 0;
    let valNext = 0;
    const clips = [];
    const addClip = (engine, voice, style, rate, split) => {
        const sentence = split === 'train' ? training[trainNext++ % training.length] : heldOut[valNext++ % heldOut.length];
        const speak = `${sentence.text.charAt(0).toUpperCase()}${sentence.text.slice(1)}.`;
        const name = engine === 'picovox' ? `${voice}-${style}` : voice.replace(/[^A-Za-z]+/g, '-');
        clips.push({
            'path': `${engine}/${name}/${sentence.id}.wav`, 'id': sentence.id, engine, voice, style, rate, split, speak,
            'text': sentence.text, 'phones': sentence.phones
        });
    };
    for (const voice of PHONON_VOICES) {
        const held = HELD_OUT_VOICES.has(voice);
        for (let ix = 0; ix < (held ? Math.min(100, phononCount) : phononCount); ix += 1) {
            addClip('phonon', voice, null, 1, held ? 'val-voice' : (ix % 20 === 19 ? 'val' : 'train'));
        }
    }
    for (const voice of PICOVOX_VOICES) {
        for (let ix = 0; ix < picovoxCount; ix += 1) {
            const rng = random(clips.length + 1);
            const style = PICOVOX_STYLES[Math.floor(rng() * PICOVOX_STYLES.length)];
            addClip('picovox', voice, style, 0.8 + 0.5 * rng(), ix % 20 === 19 ? 'val' : 'train');
        }
    }
    const fragmentPaths = new Set();
    const addFragment = (engine, voice, style, rate, split) => {
        const sentence = training[trainNext++ % training.length];
        const rng = random(parseInt(sentence.id.slice(0, 8), 16));
        const words = sentence.text.split(' ');
        const groups = sentence.phones.split(' | ');
        const count = Math.min(words.length, 1 + Math.floor(4 * rng()));
        const start = Math.floor(rng() * (words.length - count + 1));
        const text = words.slice(start, start + count).join(' ');
        const id = createHash('sha256').update(text).digest('hex').slice(0, 16);
        const name = engine === 'picovox' ? `${voice}-${style}` : voice.replace(/[^A-Za-z]+/g, '-');
        if (fragmentPaths.has(`${engine}/${name}/f-${id}.wav`)) {
            return;
        }
        fragmentPaths.add(`${engine}/${name}/f-${id}.wav`);
        clips.push({
            'path': `${engine}/${name}/f-${id}.wav`, id, engine, voice, style, rate, split,
            'speak': `${text.charAt(0).toUpperCase()}${text.slice(1)}.`, text, 'phones': groups.slice(start, start + count).join(' | ')
        });
    };
    for (let ix = 0; ix < fragmentCount; ix += 1) {
        for (const voice of PHONON_VOICES.filter((name) => !HELD_OUT_VOICES.has(name))) {
            addFragment('phonon', voice, null, 1, ix % 20 === 19 ? 'val' : 'train');
        }
        for (const voice of PICOVOX_VOICES) {
            const rng = random(clips.length + 1);
            const style = PICOVOX_STYLES[Math.floor(rng() * PICOVOX_STYLES.length)];
            addFragment('picovox', voice, style, 0.8 + 0.5 * rng(), ix % 20 === 19 ? 'val' : 'train');
        }
    }

    // macOS's voices - after the others, so adding them changes no other clip's sentence
    for (const voice of MACOS_VOICES) {
        for (let ix = 0; ix < macosCount; ix += 1) {
            addClip('macos', voice, null, 1, ix % 20 === 19 ? 'val' : 'train');
        }
    }
    for (let ix = 0; ix < (macosCount > 0 ? fragmentCount : 0); ix += 1) {
        for (const voice of MACOS_VOICES) {
            addFragment('macos', voice, null, 1, ix % 20 === 19 ? 'val' : 'train');
        }
    }
    for (const clip of clips) {
        clip.file = `${outDir}/${clip.path}`;
        mkdirSync(clip.file.slice(0, clip.file.lastIndexOf('/')), {'recursive': true});
    }
    const missing = clips.filter((clip) => !existsSync(clip.file));
    console.log(`${clips.length} clips, ${missing.length} to speak`);

    // PicoVox in worker threads, Phonon two requests at a time, and macOS eight, at once
    const seconds = new Map();
    const started = performance.now();
    let done = 0;
    const progress = () => {
        done += 1;
        if (done % 500 === 0) {
            console.log(`  ${done} of ${missing.length} (${((performance.now() - started) / 60000).toFixed(1)} min)`);
        }
    };
    const picovoxMissing = missing.filter((clip) => clip.engine === 'picovox');
    const jobs = Math.max(1, availableParallelism() - 4);
    const picovoxDone = Promise.all(Array.from({'length': jobs}, (_unused, index) => new Promise((resolve, reject) => {
        const workerClips = picovoxMissing.filter((_clip, ix) => ix % jobs === index);
        const worker = new Worker(new URL(import.meta.url), {'workerData': {'clips': workerClips}});
        worker.on('message', () => progress());
        worker.on('error', reject);
        worker.on('exit', resolve);
    })));
    const phononQueue = missing.filter((clip) => clip.engine === 'phonon');
    const phononDone = Promise.all(Array.from({'length': 2}, async () => {
        while (phononQueue.length > 0) {
            const clip = phononQueue.shift();
            writeFileSync(clip.file, wavBytes(await phononSpeech(clip), SAMPLE_RATE));
            progress();
        }
    }));
    const macosQueue = missing.filter((clip) => clip.engine === 'macos');
    const macosDone = Promise.all(Array.from({'length': 8}, async () => {
        while (macosQueue.length > 0) {
            const clip = macosQueue.shift();
            writeFileSync(clip.file, wavBytes(await macosSpeech(clip), SAMPLE_RATE));
            rmSync(`${clip.file}.tmp.wav`);
            progress();
        }
    }));
    await Promise.all([picovoxDone, phononDone, macosDone]);

    // The manifest - each clip's duration from its file
    const lines = clips.map(({file, 'speak': _speak, rate, ...clip}) => {
        const bytes = readFileSync(file);
        seconds.set(clip.path, (bytes.length - 44) / 2 / SAMPLE_RATE);
        return JSON.stringify({...clip, 'rate': Number(rate.toFixed(3)), 'seconds': Number(seconds.get(clip.path).toFixed(3))});
    });
    writeFileSync(`${outDir}/clips.jsonl`, `${lines.join('\n')}\n`);
    const hours = (split) => clips.filter((clip) => clip.split === split).reduce((total, clip) => total + seconds.get(clip.path), 0) / 3600;
    console.log(`${outDir}/clips.jsonl: train ${hours('train').toFixed(1)} h, val ${hours('val').toFixed(1)} h, ` +
        `val-voice ${hours('val-voice').toFixed(1)} h`);
}
