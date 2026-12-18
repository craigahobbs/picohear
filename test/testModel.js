// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {Hearer, parseSafetensors} from '../lib/model.js';
import {BANDS} from '../lib/features.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// A safetensors file's bytes - tensors {name: [shape, values]}
function safetensors(tensors, metadata, dtype = 'F32') {
    const header = {'__metadata__': metadata};
    let offset = 0;
    for (const [name, [shape, values]] of Object.entries(tensors)) {
        header[name] = {dtype, shape, 'data_offsets': [offset, offset + 4 * values.length]};
        offset += 4 * values.length;
    }
    let json = JSON.stringify(header);
    json += ' '.repeat((8 - (json.length % 8)) % 8);
    const bytes = new Uint8Array(8 + json.length + offset);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
    bytes.set(new TextEncoder().encode(json), 8);
    let position = 8 + json.length;
    for (const [, values] of Object.values(tensors)) {
        bytes.set(new Uint8Array(Float32Array.from(values).buffer), position);
        position += 4 * values.length;
    }
    return bytes;
}


// A small network: 2 channels, kernel 3, a block of dilation 2, 3 classes - channel 0 hears band 0, channel 1 band 1
function smallNetwork() {
    const input = new Array(2 * BANDS * 3).fill(0);
    input[(0 * BANDS + 0) * 3 + 1] = 1;
    input[(1 * BANDS + 1) * 3 + 1] = 1;
    return safetensors({
        'input.weight': [[2, BANDS, 3], input],
        'input.bias': [[2], [0, 0]],
        'blocks.0.depthwise.weight': [[2, 3], [0, 1, 0, 0, 1, 0]],
        'blocks.0.pointwise.weight': [[2, 2], [1, 0, 0, 1]],
        'blocks.0.pointwise.bias': [[2], [0, 0]],
        'output.weight': [[3, 2], [0, 0, 1, 0, 0, 1]],
        'output.bias': [[3], [0, 0, 0]]
    }, {'channels': '2', 'dilations': '[2]'});
}


test('parseSafetensors', () => {
    const {tensors, metadata} = parseSafetensors(safetensors({'a': [[2], [1, 2]], 'b': [[1, 1], [3]]}, {'x': 'y'}));
    assert.deepEqual(metadata, {'x': 'y'});
    assert.deepEqual(tensors.a.shape, [2]);
    assert.deepEqual([...tensors.a.data], [1, 2]);
    assert.deepEqual([...tensors.b.data], [3]);
    assert.throws(() => parseSafetensors(safetensors({'a': [[1], [1]]}, {}, 'F16')), /a: dtype F16, not F32/);
    assert.deepEqual(parseSafetensors(safetensors({'a': [[1], [1]]}, undefined)).metadata, {});
});


test('Hearer.logProbs', () => {
    const hearer = new Hearer(smallNetwork());
    assert.equal(hearer.channels, 2);
    assert.deepEqual(hearer.dilations, [2]);
    assert.equal(hearer.classes, 3);

    // Four frames: band 0 loud in the first two, band 1 in the last two - two outputs (stride 2)
    const frames = new Float32Array(4 * BANDS);
    frames[0 * BANDS + 0] = 2;
    frames[1 * BANDS + 0] = 2;
    frames[2 * BANDS + 1] = 3;
    frames[3 * BANDS + 1] = -1;
    const logProbs = hearer.logProbs(frames, 4);
    assert.equal(logProbs.length, 2 * 3);

    // Output 0 sees frame 0 (channel 0: 2), output 1 frame 2 (channel 1: 3); the block doubles each (the residual)
    const expected = [[0, 4, 0], [0, 0, 6]].map((scores) => {
        const total = Math.log(scores.reduce((sum, score) => sum + Math.exp(score), 0));
        return scores.map((score) => score - total);
    }).flat();
    for (const [ix, value] of expected.entries()) {
        assert.ok(Math.abs(logProbs[ix] - value) < 1e-5, `${ix}: ${logProbs[ix]} != ${value}`);
    }
    assert.equal(hearer.logProbs(new Float32Array(0), 0).length, 0);
});
