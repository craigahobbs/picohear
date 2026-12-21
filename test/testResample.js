// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {Resampler, resample} from '../lib/resample.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// A tone, and a level in dBFS
const sine = (length, rate, frequency, amplitude = 0.5) =>
    Float32Array.from({length}, (_unused, ix) => amplitude * Math.sin(2 * Math.PI * frequency * ix / rate));
const level = (samples) => 10 * Math.log10(samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length);


test('Resampler - 48 kHz to 16 kHz: a third of the samples, streamed in any blocks, a tone kept and a high one removed', () => {
    const input = sine(48000, 48000, 440);
    const whole = new Resampler(48000).process(input);
    const resampler = new Resampler(48000);
    const blocks = [];
    for (let offset = 0; offset < input.length; offset += 2048) {
        blocks.push(...resampler.process(input.subarray(offset, offset + 2048)));
    }
    assert.deepEqual(Float32Array.from(blocks), whole);
    assert(Math.abs(whole.length - 16000) <= 8);
    assert(Math.abs(level(whole.subarray(100, 15000)) - level(input)) < 0.5);
    const high = new Resampler(48000).process(sine(48000, 48000, 12000));
    assert(level(high.subarray(100, 15000)) < -40);
});


test('Resampler - 8 kHz up to 16 kHz', () => {
    const output = new Resampler(8000).process(sine(8000, 8000, 300));
    assert(Math.abs(output.length - 16000) <= 16);
    assert.equal(new Resampler(8000).process(new Float32Array(0)).length, 0);
});


test('Resampler - a rate that isn\'t one', () => {
    for (const rate of [0, -48000, Infinity, Number.NaN, '48000', undefined]) {
        const error = new RangeError(`PicoHear: the sample rate is ${rate}, not a positive number`);
        assert.throws(() => new Resampler(rate), error);
    }
    assert.throws(() => new Resampler(48000, 0), new RangeError('PicoHear: the sample rate is 0, not a positive number'));
});


test('resample - a whole utterance, to its end', () => {
    for (const [rate, length] of [[48000, 4800], [44100, 4410], [22050, 2205], [8000, 800]]) {
        const output = resample(sine(length, rate, 440), rate);
        assert.equal(output.length, 1600);
        assert(Math.abs(level(output.subarray(100, 1500)) - level(sine(length, rate, 440))) < 0.5);
    }
    assert.equal(resample(new Float32Array(0), 48000).length, 0);
});
