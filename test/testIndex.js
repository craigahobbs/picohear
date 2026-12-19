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


test('PicoHear.transcribe', () => {
    const words = encodeWords({'words': ['a'], 'phones': ['AH'], 'unigrams': [-1, -1], 'backoffs': {}, 'bigrams': {}});
    const hearer = new PicoHear(sayingAh(), words);
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'a');
    assert.equal(hearer.transcribe(new Float32Array(100)), '');
});


test('PicoHear.expect', () => {
    const words = encodeWords({'words': ['a'], 'phones': ['AH'], 'unigrams': [-1, -1], 'backoffs': {}, 'bigrams': {}});
    const hearer = new PicoHear(sayingAh(), words);
    hearer.expect(phraseModel([{'text': 'uh', 'phones': 'AH'}]));
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'uh');
    hearer.expect(phraseModel([{'text': 'a', 'phones': 'AH'}]), 0.5);
    assert.equal(hearer.transcribe(new Float32Array(8000)), 'a');
});
