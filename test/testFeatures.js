// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {BANDS, SAMPLE_RATE, logMel} from '../lib/features.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// A tone (Hz) from a start sample to the end
function tone(hz, length, start = 0) {
    return Float32Array.from({length}, (_unused, ix) => (ix < start ? 0 : 0.5 * Math.sin(2 * Math.PI * hz * ix / SAMPLE_RATE)));
}


test('logMel, the frame count - a frame for each 512-sample window every 160 samples', () => {
    assert.equal(logMel(new Float32Array(511)).count, 0);
    assert.equal(logMel(new Float32Array(512)).count, 1);
    assert.equal(logMel(new Float32Array(671)).count, 1);
    assert.equal(logMel(new Float32Array(672)).count, 2);
    assert.equal(logMel(new Float32Array(16000)).frames.length, 97 * BANDS);
});


test('logMel, silence before the audio', () => {
    // As if the audio began with it
    const after = new Float32Array(4000);
    after.set(tone(1000, 3200), 800);
    assert.deepEqual(logMel(tone(1000, 3200), 800), logMel(after));
});


test('logMel, silence - each band at its mean', () => {
    const {frames} = logMel(new Float32Array(4000));
    assert.ok(frames.every((value) => value === 0));
});


test('logMel, a steady tone - each band at its mean', () => {
    const {frames} = logMel(tone(1000, 8000));
    assert.ok(frames.every((value) => Math.abs(value) < 1e-3));
});


test('logMel, a tone that begins - its band rises most', () => {
    const {frames, count} = logMel(tone(1000, 16000, 8000));
    const rise = Array.from({'length': BANDS}, (_unused, band) => frames[(count - 1) * BANDS + band] - frames[band]);
    const loudest = rise.indexOf(Math.max(...rise));
    const centers = Array.from({'length': BANDS + 2}, (_unused, ix) => {
        const mel = (hz) => 2595 * Math.log10(1 + hz / 700);
        return 700 * (10 ** ((mel(60) + (mel(7600) - mel(60)) * ix / (BANDS + 1)) / 2595) - 1);
    });
    assert.ok(centers[loudest] < 1000 && centers[loudest + 2] > 1000, `band ${loudest}`);
});


test('logMel, a sample that isn\'t a finite number', () => {
    for (const value of [Number.NaN, Infinity, -Infinity]) {
        const audio = new Float32Array(1000);
        audio[700] = value;
        assert.throws(() => logMel(audio), new RangeError(`PicoHear: the audio's sample 700 is ${value}, not a finite number`));
    }
});
