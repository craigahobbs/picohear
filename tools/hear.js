// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// An exported model's phone log-probabilities for a measurement set, as the package computes them (lib/features.js
// and lib/model.js) - python -m picohear_train.outputs's files, for the decoder's measurements (tools/wer.js) of what
// ships (a quantized model, say)
//
//     node tools/hear.js <model.safetensors or lib/models/networkModel.js> <manifest> <field> <value> <out prefix>
//         [--jobs=<count>] [--limit=<clips>]

import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads';
import {dirname, join} from 'node:path';
import {readFileSync, writeFileSync} from 'node:fs';
import {Buffer} from 'node:buffer';
import {Hearer} from '../lib/model.js';
import {availableParallelism} from 'node:os';
import {logMel} from '../lib/features.js';
import {modelFile} from './modelModule.js';
import process from 'node:process';
import {readWav} from './wav.js';


// A worker: each of its clips' log-probabilities
if (!isMainThread) {
    const {modelPath, paths} = workerData;
    const hearer = new Hearer(await modelFile(modelPath));
    parentPort.postMessage(paths.map((path) => {
        const {frames, count} = logMel(readWav(path));
        return hearer.logProbs(frames, count);
    }));
} else {
    const args = process.argv.slice(2);
    const option = (name, fallback) => Number(args.find((arg) => arg.startsWith(`--${name}=`))?.split('=')[1] ?? fallback);
    const [modelPath, manifest, field, value, out] = args.filter((arg) => !arg.startsWith('--'));
    const clips = readFileSync(manifest, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
        .filter((clip) => String(clip[field]) === value).slice(0, option('limit', Infinity));

    // The clips in interleaved shares, one per worker
    const jobs = Math.min(clips.length, option('jobs', Math.max(1, availableParallelism() - 4)));
    const shares = await Promise.all(Array.from({'length': jobs}, (_unused, job) => new Promise((resolve, reject) => {
        const paths = clips.filter((_clip, ix) => ix % jobs === job).map((clip) => join(dirname(manifest), clip.path));
        const worker = new Worker(new URL(import.meta.url), {'workerData': {modelPath, paths}});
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
