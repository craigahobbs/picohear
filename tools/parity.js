// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The parity check: lib/features.js and lib/model.js against PyTorch, on a clip (python -m picohear_train.export's
// --check file) - the largest differences of the log-mel frames and the phone log-probabilities, and the greedy phones
//
//     node tools/parity.js <model.safetensors> <check.json>

import {Hearer} from '../lib/model.js';
import {PHONES} from '../lib/decoder.js';
import {logMel} from '../lib/features.js';
import {modelFile} from './modelModule.js';
import process from 'node:process';
import {readFileSync} from 'node:fs';
import {readWav} from './wav.js';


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
export async function main([modelPath, checkPath]) {
    const check = JSON.parse(readFileSync(checkPath, 'utf8'));
    const hearer = new Hearer(await modelFile(modelPath));
    const started = performance.now();
    const {frames, count} = logMel(readWav(check.wav));
    const featuresMs = performance.now() - started;
    const logProbs = hearer.logProbs(frames, count);
    const modelMs = performance.now() - started - featuresMs;
    const largest = (ours, theirs) => Math.max(...theirs.flat().map((value, ix) => Math.abs(value - ours[ix])));
    console.log(`frames: ${count} (PyTorch ${check.frames.length}), largest difference ` +
        `${largest(frames, check.frames).toExponential(2)} - ${featuresMs.toFixed(0)} ms`);
    console.log(`log-probabilities: ${logProbs.length / hearer.classes} (PyTorch ${check.logProbs.length}), largest difference ` +
        `${largest(logProbs, check.logProbs).toExponential(2)} - ${modelMs.toFixed(0)} ms for ${(count / 100).toFixed(1)} s of speech`);
    const ours = greedy(logProbs, hearer.classes);
    const theirs = greedy(Float32Array.from(check.logProbs.flat()), hearer.classes);
    console.log(`greedy phones ${ours === theirs ? 'the same' : 'DIFFERENT'}: ${ours}`);
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
