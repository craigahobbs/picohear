// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {PHONES, PicoHear, Resampler, SAMPLE_RATE, phraseModel} from '../lib/index.js';
import {strict as assert} from 'node:assert';
import {synthesize} from 'picovox';
import test from 'node:test';


// The package's model, loaded once
const hear = new PicoHear();


// PicoVox saying text at a sample rate - after 0.3 s of quiet, as a voice detector keeps before speech
async function speech(text, sampleRate = SAMPLE_RATE) {
    const {samples} = await synthesize(text, {sampleRate});
    const audio = new Float32Array(Math.round(0.3 * sampleRate) + samples.length);
    audio.set(samples, Math.round(0.3 * sampleRate));
    return audio;
}


test('PicoHear exports', () => {
    assert.equal(SAMPLE_RATE, 16000);
    assert.equal(PHONES.length, 39);
    assert.equal(typeof Resampler, 'function');
});


test('PicoHear.transcribe', async () => {
    hear.expect([]);
    assert.equal(hear.transcribe(await speech('Go back to the start.')), 'go back to the start');

    // Numbers as digits; another sample rate
    assert.equal(hear.transcribe(await speech('Show page two.', 48000), {'sampleRate': 48000}), 'show page 2');

    // Quiet, and too short to hear
    assert.equal(hear.transcribe(new Float32Array(SAMPLE_RATE)), '');
    assert.equal(hear.transcribe(new Float32Array(100)), '');
});


test('PicoHear.transcribe - speech that starts at the first sample', async () => {
    // Without the silence before it (SILENCE), "check" is heard "at"
    hear.expect([]);
    const audio = await speech('Check my balance.');
    assert.equal(hear.transcribe(audio.slice(audio.findIndex((sample) => Math.abs(sample) > 0.02))), 'check my balance');
});


test('PicoHear.transcribe - the same audio, changed, is heard again', async () => {
    const audio = await speech('Go back to the start.');
    assert.equal(hear.transcribe(audio), 'go back to the start');
    audio.fill(0);
    assert.equal(hear.transcribe(audio), '');
});


test('PicoHear.transcribe - errors', () => {
    // Audio that isn't a Float32Array (an AudioBuffer, an array), or isn't finite
    for (const audio of [[0, 0], new Float64Array(8000), {'length': 8000}]) {
        assert.throws(() => hear.transcribe(audio), new TypeError('PicoHear: the audio is a Float32Array'));
    }
    assert.throws(() => hear.transcribe(new Float32Array([0, Number.NaN])), /^RangeError: PicoHear: the audio's sample 1 is NaN/);

    // A sample rate that isn't one (kHz, say)
    for (const sampleRate of [16, '16000', 200000, Number.NaN]) {
        assert.throws(
            () => hear.transcribe(new Float32Array(8000), {sampleRate}),
            new RangeError(`PicoHear: the sample rate is ${sampleRate}, not from 8000 to 192000`)
        );
    }
});


test('PicoHear.expect', async () => {
    // A word the word list hasn't, with its phones
    const audio = await speech('Open zorbify.', 22050);
    hear.expect([]);
    assert.notEqual(hear.transcribe(audio, {'sampleRate': 22050}), 'open zorbify');
    hear.expect(['Go  back', {'text': 'open zorbify', 'phones': 'OW P AH N | Z AO R B IH F AY'}]);
    assert.equal(hear.transcribe(audio, {'sampleRate': 22050}), 'open zorbify');

    // General speech - and none expected
    assert.notEqual(hear.transcribe(audio, {'sampleRate': 22050, 'expected': false}), 'open zorbify');
    hear.expect([]);
    assert.notEqual(hear.transcribe(audio, {'sampleRate': 22050}), 'open zorbify');

    // Their model, made ahead - with its triples, or without (a site's build before them)
    const model = phraseModel([{'text': 'open zorbify', 'phones': 'OW P AH N | Z AO R B IH F AY'}]);
    hear.expect(model, {'weight': 0.9});
    assert.equal(hear.transcribe(audio, {'sampleRate': 22050}), 'open zorbify');
    hear.expect({'words': model.words, 'pairs': model.pairs});
    assert.equal(hear.transcribe(audio, {'sampleRate': 22050}), 'open zorbify');
});


test('PicoHear.expect - one that fails keeps the phrases before', async () => {
    const audio = await speech('Open zorbify.');
    hear.expect([{'text': 'open zorbify', 'phones': 'OW P AH N | Z AO R B IH F AY'}]);
    assert.throws(() => hear.expect(['go back'], {'weight': 1}), new RangeError("PicoHear: the phrases' weight is 1, not from 0 up to 1"));
    assert.throws(
        () => hear.expect(['go to zorbify', 'zorbify qux']),
        new Error('PicoHear: the phrase "go to zorbify" has words that aren\'t in the word list ("zorbify") - give its phones')
    );
    assert.throws(() => hear.expect([{'text': 'zorbo', 'phones': 'Z AO0 R B OW'}]), /isn't one of PHONES/);
    assert.throws(() => hear.expect([{'text': 'oh no', 'phones': 'OW'}]), /isn't its words, each with its phones/);
    const bad = [
        'go back', null, {'words': {}}, {'words': null, 'pairs': []}, {'words': {}, 'pairs': [], 'triples': null},
        {'words': {}, 'pairs': [], 'triples': {'contexts': null, 'distributions': []}},
        {'words': {}, 'pairs': [], 'triples': {'contexts': {}}}
    ];
    for (const phrases of bad) {
        assert.throws(() => hear.expect(phrases), new TypeError("PicoHear: the phrases are a list, or their model (phraseModel's)"));
    }
    for (const phrase of [null, 42, {'text': 'go back'}]) {
        const error = new TypeError("PicoHear: phrase 1 isn't its words and their phones ({'text', 'phones'})");
        assert.throws(() => hear.expect(['go back', phrase]), error);
    }
    assert.equal(hear.transcribe(audio), 'open zorbify');
});
