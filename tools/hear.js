// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// An exported model's phone log-probabilities for a measurement set, as the package computes them (lib/features.js
// and lib/model.js) - python -m picohear_train.outputs's files, for the decoder's measurements (tools/wer.js) of what
// ships (a quantized model, say)
//
//     node tools/hear.js <model.safetensors or lib/models/networkModel.js> <manifest> <field> <value> <out prefix>
//         [--lead-in] [--jobs=<count>] [--limit=<clips>]
//
// With --lead-in, each clip is heard end to end, as a page hears it: quiet noise around the speech, 0.3 s before (the
// voice detector's lead-in) and 0.5 s after (its end-of-speech wait) - as voice-commands' validator hears. A clip that
// starts speaking at its first sample (macOS's say) loses its first phone without it, so the commands are measured with
// it (tools/commands.js).

import {SAMPLE_RATE, logMel} from '../lib/features.js';
import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads';
import {dirname, join} from 'node:path';
import {readFileSync, writeFileSync} from 'node:fs';
import {Buffer} from 'node:buffer';
import {Hearer} from '../lib/model.js';
import {availableParallelism} from 'node:os';
import {modelFile} from './modelModule.js';
import process from 'node:process';
import {readWav} from './wav.js';


// A clip's audio - with the lead-in, quiet noise (a fixed sequence, at about -64 dBFS) for 0.3 s before the speech and
// 0.5 s after
function clipAudio(path, leadIn) {
    const speech = readWav(path);
    if (!leadIn) {
        return speech;
    }
    let seed = 1;
    const noise = Float32Array.from({'length': 0.8 * SAMPLE_RATE}, () => {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        return (seed / 2147483648 - 0.5) * 0.002;
    });
    const before = 0.3 * SAMPLE_RATE;
    const audio = new Float32Array(noise.length + speech.length);
    audio.set(noise.subarray(0, before));
    audio.set(speech, before);
    audio.set(noise.subarray(before), before + speech.length);
    return audio;
}


// Main - the clips' log-probabilities, by workers
export async function main(args) {
    const option = (name, fallback) => Number(args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback);
    const [modelPath, manifest, field, value, out] = args.filter((arg) => !arg.startsWith('--'));
    const clips = readFileSync(manifest, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
        .filter((clip) => String(clip[field]) === value).slice(0, option('limit', Infinity));

    // The clips in interleaved shares, one per worker
    const jobs = Math.min(clips.length, option('jobs', Math.max(1, availableParallelism() - 4)));
    const shares = await Promise.all(Array.from({'length': jobs}, (_unused, job) => new Promise((resolve, reject) => {
        const paths = clips.filter((_clip, ix) => ix % jobs === job).map((clip) => join(dirname(manifest), clip.path));
        const worker = new Worker(new URL(import.meta.url), {'workerData': {modelPath, paths, 'leadIn': args.includes('--lead-in')}});
        worker.on('message', resolve);
        worker.on('error', reject);
    })));
    const outputs = clips.map((_clip, ix) => shares[ix % jobs][Math.floor(ix / jobs)]);
    writeFileSync(`${out}.bin`, Buffer.concat(outputs.map((output) => Buffer.from(output.buffer, output.byteOffset, output.byteLength))));
    writeFileSync(`${out}.json`, JSON.stringify(clips.map((clip, ix) => ({
        'path': clip.path, 'voice': clip.voice, 'text': clip.text, 'frames': outputs[ix].length / 40
    }))));
    console.log(`${out}: ${clips.length} clips, ${outputs.reduce((sum, output) => sum + output.length / 40, 0)} frames`);
}


// A worker: each of its clips' log-probabilities
if (!isMainThread) {
    const {modelPath, paths, leadIn} = workerData;
    const hearer = new Hearer(await modelFile(modelPath));
    parentPort.postMessage(paths.map((path) => {
        const {frames, count} = logMel(clipAudio(path, leadIn));
        return hearer.logProbs(frames, count);
    }));
} else if (import.meta.main) {
    await main(process.argv.slice(2));
}
