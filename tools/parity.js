// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The parity check: lib/features.js and lib/model.js against PyTorch, on a clip (python -m picohear_train.export's
// --check file) - the largest differences of the log-mel frames and the phone log-probabilities, and the greedy phones
//
//     node tools/parity.js <model.safetensors> <check.json>

import {Hearer} from '../lib/model.js';
import {PHONES} from '../lib/decoder.js';
import {logMel} from '../lib/features.js';
import process from 'node:process';
import {readFileSync} from 'node:fs';


// A 16-bit mono WAV file's samples, from -1 to 1
function readWav(path) {
    const bytes = readFileSync(path);
    for (let offset = 12; offset + 8 <= bytes.length; offset += 8 + bytes.readUInt32LE(offset + 4)) {
        if (bytes.toString('ascii', offset, offset + 4) === 'data') {
            const size = Math.min(bytes.readUInt32LE(offset + 4), bytes.length - offset - 8);
            return Float32Array.from({'length': size >> 1}, (_, ix) => bytes.readInt16LE(offset + 8 + 2 * ix) / 32768);
        }
    }
    throw new Error(`${path}: no data chunk`);
}


// The greedy phones of log-probabilities (outputs x classes)
function greedy(logProbs, classes) {
    const phones = [];
    let previous = 0;
    for (let frame = 0; frame < logProbs.length / classes; frame += 1) {
        let best = 0;
        for (let phone = 1; phone < classes; phone += 1) {
            if (logProbs[frame * classes + phone] > logProbs[frame * classes + best]) {
                best = phone;
            }
        }
        if (best !== 0 && best !== previous) {
            phones.push(PHONES[best - 1]);
        }
        previous = best;
    }
    return phones.join(' ');
}


// Main
const [modelPath, checkPath] = process.argv.slice(2);
const check = JSON.parse(readFileSync(checkPath, 'utf8'));
const hearer = new Hearer(readFileSync(modelPath));
const started = performance.now();
const {frames, count} = logMel(readWav(check.wav));
const featuresMs = performance.now() - started;
const logProbs = hearer.logProbs(frames, count);
const modelMs = performance.now() - started - featuresMs;
const largest = (ours, theirs) => Math.max(...theirs.flat().map((value, ix) => Math.abs(value - ours[ix])));
console.log(`frames: ${count} (PyTorch ${check.frames.length}), largest difference ${largest(frames, check.frames).toExponential(2)} - ${featuresMs.toFixed(0)} ms`);
console.log(`log-probabilities: ${logProbs.length / hearer.classes} (PyTorch ${check.logProbs.length}), largest difference ` +
    `${largest(logProbs, check.logProbs).toExponential(2)} - ${modelMs.toFixed(0)} ms for ${(count / 100).toFixed(1)} s of speech`);
const ours = greedy(logProbs, hearer.classes);
const theirs = greedy(Float32Array.from(check.logProbs.flat()), hearer.classes);
console.log(`greedy phones ${ours === theirs ? 'the same' : 'DIFFERENT'}: ${ours}`);
