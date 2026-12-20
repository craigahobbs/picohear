// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {BANDS, PHONES, PicoHear, encodeWords, phraseModel} from '../lib/index.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// A network that always says AH - its output bias alone (2 channels, a block, 40 classes)
function sayingAh() {
    const tensors = {
        'input.weight': [[2, BANDS, 5], new Array(2 * BANDS * 5).fill(0)],
        'input.bias': [[2], [0, 0]],
        'blocks.0.depthwise.weight': [[2, 5], new Array(10).fill(0)],
        'blocks.0.pointwise.weight': [[2, 2], [0, 0, 0, 0]],
        'blocks.0.pointwise.bias': [[2], [0, 0]],
        'output.weight': [[40, 2], new Array(80).fill(0)],
        'output.bias': [[40], Array.from({'length': 40}, (_unused, ix) => (ix === PHONES.indexOf('AH') + 1 ? 5 : 0))]
    };
    let json = JSON.stringify({...Object.fromEntries(Object.entries(tensors).map(([name, [shape]], ix, entries) => {
        const start = entries.slice(0, ix).reduce((sum, [, [, values]]) => sum + 4 * values.length, 0);
        return [name, {'dtype': 'F32', shape, 'data_offsets': [start, start + 4 * tensors[name][1].length]}];
    })), '__metadata__': {'channels': '2', 'dilations': '[1]'}});
    json += ' '.repeat((8 - (json.length % 8)) % 8);
    const data = Float32Array.from(Object.values(tensors).flatMap(([, values]) => values));
    const bytes = new Uint8Array(8 + json.length + data.byteLength);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
    bytes.set(new TextEncoder().encode(json), 8);
    bytes.set(new Uint8Array(data.buffer), 8 + json.length);
    return bytes;
}


const WORDS = encodeWords({'words': ['a'], 'phones': ['AH'], 'unigrams': [-1, -1], 'backoffs': {}, 'bigrams': {}});


test('PicoHear.transcribe', () => {
    const hearer = new PicoHear(sayingAh(), WORDS);
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'a');
    assert.equal(hearer.transcribe(new Float32Array(100)), '');

    // Audio that isn't a Float32Array (an AudioBuffer, an array), or isn't finite
    for (const audio of [[0, 0], new Float64Array(8000), {'length': 8000}]) {
        assert.throws(() => hearer.transcribe(audio), new TypeError('PicoHear: the audio is a Float32Array of 16 kHz samples'));
    }
    assert.throws(() => hearer.transcribe(new Float32Array([0, Number.NaN])), /^RangeError: PicoHear: the audio's sample 1 is NaN/);
});


test('PicoHear, the files - Uint8Array or ArrayBuffer', () => {
    const model = sayingAh();
    const hearer = new PicoHear(model.buffer, WORDS.slice().buffer);
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'a');
    const error = (name) => new TypeError(`PicoHear: the ${name} file's bytes are a Uint8Array or an ArrayBuffer`);
    assert.throws(() => new PicoHear([...model], WORDS), error('model'));
    assert.throws(() => new PicoHear(model, 'words.bin'), error('word'));

    // The files swapped
    assert.throws(() => new PicoHear(WORDS, model), /^Error: PicoHear: the model file is truncated or corrupt/);
    assert.throws(() => new PicoHear(model, model), /^Error: PicoHear: the word file is truncated or corrupt \(not a word file\)$/);
});


test('PicoHear.expect', () => {
    const hearer = new PicoHear(sayingAh(), WORDS);
    hearer.expect(phraseModel([{'text': 'uh', 'phones': 'AH'}]));
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'uh');
    hearer.expect(phraseModel([{'text': 'a', 'phones': 'AH'}]), 0.5);
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'a');
});


test('PicoHear.expect - one that fails keeps the phrases before', () => {
    const hearer = new PicoHear(sayingAh(), WORDS);
    hearer.expect(phraseModel([{'text': 'uh', 'phones': 'AH'}]));
    assert.throws(() => hearer.expect(phraseModel([{'text': 'oh', 'phones': 'OW'}]), 2), RangeError);
    assert.throws(() => hearer.expect({'words': {'oh': 'OW0'}, 'pairs': []}), /isn't one of PHONES/);
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'uh');
});
