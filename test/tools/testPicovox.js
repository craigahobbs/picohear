// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {strict as assert} from 'node:assert';
import picovox from '../../tools/voices/picovox.js';
import {readWav} from '../../tools/wav.js';
import {synthesize} from 'picovox';
import {tempDir} from '../helpers.js';
import test from 'node:test';


test('picovox, its voices', () => {
    assert.equal(picovox.engine, 'picovox');
    assert.equal(new Set(picovox.voices).size, 12);
    assert.equal(picovox.heldOut.size, 0);
});


test('picovox.clip', () => {
    // The style, then the rate - from 0.8 to 1.3
    const numbers = [0.5, 0.5, 0, 0, 0.999, 0.999];
    const rng = () => numbers.shift();
    assert.deepEqual(picovox.clip(rng), {'style': 'happy', 'rate': 1.05});
    assert.deepEqual(picovox.clip(rng), {'style': 'neutral', 'rate': 0.8});
    const {style, rate} = picovox.clip(rng);
    assert.equal(style, 'whisper');
    assert.ok(rate > 1.29 && rate < 1.3);
});


test('picovox.speak', async (context) => {
    const dir = tempDir(context);
    const clips = [
        {'file': `${dir}/one.wav`, 'voice': 'male', 'style': 'neutral', 'rate': 1, 'speak': 'One.'},
        {'file': `${dir}/two.wav`, 'voice': 'amy', 'style': 'happy', 'rate': 1.2, 'speak': 'Two.'}
    ];
    let done = 0;
    await picovox.speak(clips, () => {
        done += 1;
    });
    assert.equal(done, 2);

    // Each clip is PicoVox saying it so - to 16 bits
    for (const {file, speak, voice, style, rate} of clips) {
        const samples = readWav(file);
        const {'samples': expected} = await synthesize(speak, {voice, style, rate, 'sampleRate': 16000});
        assert.equal(samples.length, expected.length);
        assert.ok(samples.every((sample, ix) => Math.abs(sample - Math.max(-1, Math.min(1, expected[ix]))) < 1e-4));
    }

    // No clips, and one with a voice that isn't one
    await picovox.speak([], assert.fail);
    await assert.rejects(picovox.speak([{...clips[0], 'voice': 'nobody'}], assert.fail), /nobody/);
});
