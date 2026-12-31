// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {instantTimers, network, tempDir} from '../helpers.js';
import {readWav, wavBytes} from '../../tools/wav.js';
import {strict as assert} from 'node:assert';
import {existsSync} from 'node:fs';
import phonon from '../../tools/voices/phonon.js';
import test from 'node:test';


const TAGS = 'http://localhost:11434/api/tags';
const SPEECH = 'http://localhost:11434/v1/audio/speech';
const PINNED = JSON.stringify({'models': [{'name': 'other', 'digest': '1'}, {'name': 'phonon:latest', 'digest': '58f58601e4e8abcd'}]});

// Phonon's streamed WAV - 0.1 s at 24 kHz, its data chunk's size unknown
const WAV = wavBytes(new Float32Array(2400).fill(0.25), 24000);
WAV.writeUInt32LE(0xffffffff, 40);


test('phonon, its voices', () => {
    assert.equal(phonon.engine, 'phonon');
    assert.equal(new Set(phonon.voices).size, 37);
    assert.ok([...phonon.heldOut].every((voice) => phonon.voices.includes(voice)));
});


test('phonon.speak', async (context) => {
    const dir = tempDir(context);
    const delays = instantTimers(context);
    const clips = [
        {'file': `${dir}/one.wav`, 'voice': 'Maeve', 'speak': 'One.'}, {'file': `${dir}/two.wav`, 'voice': 'Hugh', 'speak': 'Two.'},
        {'file': `${dir}/three.wav`, 'voice': 'Alfie', 'speak': 'Three.'}
    ];

    // The first request fails, and is made again
    const requests = network(context, {[TAGS]: [PINNED], [SPEECH]: [500, WAV, WAV, WAV]});
    let done = 0;
    await phonon.speak(clips, () => {
        done += 1;
    });
    assert.equal(done, 3);
    assert.deepEqual(delays, [2000]);
    assert.equal(clips.length, 3);

    // Each clip is asked for, in its voice
    assert.deepEqual(requests.map(([url]) => url), [TAGS, ...new Array(4).fill(SPEECH)]);
    assert.ok(requests.slice(1).every(([, {method}]) => method === 'POST'));
    const bodies = requests.slice(1).map(([, {body}]) => JSON.parse(body));
    assert.deepEqual(bodies.filter(({input}) => input === 'One.'), new Array(2).fill({
        'model': 'phonon:latest', 'voice': 'Maeve', 'input': 'One.'
    }));
    assert.deepEqual(bodies.filter(({input}) => input !== 'One.').map(({voice}) => voice).sort(), ['Alfie', 'Hugh']);

    // Its speech is 0.1 s at 16 kHz - as loud, but at its ends (the resampling's)
    for (const {file} of clips) {
        const samples = readWav(file);
        assert.equal(samples.length, 1600);
        assert.ok(samples.slice(200, 1400).every((sample) => Math.abs(sample - 0.25) < 0.01));
    }
});


test('phonon.speak, no clips', async (context) => {
    const requests = network(context, {});
    await phonon.speak([], assert.fail);
    assert.deepEqual(requests, []);
});


test('phonon.speak, another checkpoint', async (context) => {
    const file = `${tempDir(context)}/one.wav`;
    const models = (list) => JSON.stringify({'models': list});
    network(context, {[TAGS]: [500, models([]), models([{'name': 'phonon:latest', 'digest': '123456789abcdef'}])]});
    for (const message of [
        'Phonon: HTTP 500 the error',
        'Phonon: Ollama\'s phonon:latest is not installed, not the pinned 58f58601e4e8',
        'Phonon: Ollama\'s phonon:latest is 123456789abc, not the pinned 58f58601e4e8'
    ]) {
        await assert.rejects(phonon.speak([{file, 'voice': 'Maeve', 'speak': 'One.'}], assert.fail), {message});
    }
    assert.ok(!existsSync(file));
});


test('phonon.speak, errors', async (context) => {
    const file = `${tempDir(context)}/one.wav`;
    const delays = instantTimers(context);
    const other = wavBytes(new Float32Array(100), 22050);
    network(context, {[TAGS]: [PINNED, PINNED], [SPEECH]: [500, 500, 500, 503, other]});

    // Four errors, then speech at another sample rate
    const clips = [{file, 'voice': 'Maeve', 'speak': 'One.'}];
    await assert.rejects(phonon.speak(clips, assert.fail), {'message': 'Phonon: HTTP 503 the error'});
    assert.deepEqual(delays, [2000, 4000, 6000]);
    await assert.rejects(phonon.speak(clips, assert.fail), {'message': 'Phonon\'s sample rate is 22050, not 24000'});
    assert.ok(!existsSync(file));
});
