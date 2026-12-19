// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {Hearer, parseSafetensors} from '../lib/model.js';
import {BANDS} from '../lib/features.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// A safetensors file's bytes - tensors {name: [shape, values, dtype (default F32)]}
const DTYPES = {'F32': Float32Array, 'F16': Float16Array, 'U8': Uint8Array, 'I64': BigInt64Array};

function safetensors(tensors, metadata) {
    const header = {'__metadata__': metadata};
    const arrays = [];
    let offset = 0;
    for (const [name, [shape, values, dtype = 'F32']] of Object.entries(tensors)) {
        const array = DTYPES[dtype].from(values);
        header[name] = {dtype, shape, 'data_offsets': [offset, offset + array.byteLength]};
        arrays.push(array);
        offset += array.byteLength;
    }
    let json = JSON.stringify(header);
    json += ' '.repeat((8 - (json.length % 8)) % 8);
    const bytes = new Uint8Array(8 + json.length + offset);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
    bytes.set(new TextEncoder().encode(json), 8);
    let position = 8 + json.length;
    for (const array of arrays) {
        bytes.set(new Uint8Array(array.buffer), position);
        position += array.byteLength;
    }
    return bytes;
}


// Integers of bits each, packed into bytes (least significant bit first)
function pack(integers, bits) {
    const packed = new Array(Math.ceil(integers.length * bits / 8)).fill(0);
    for (const [ix, integer] of integers.entries()) {
        for (let bit = 0; bit < bits; bit += 1) {
            const position = ix * bits + bit;
            packed[position >> 3] |= ((integer >> bit) & 1) << (position & 7);
        }
    }
    return packed;
}


// A small network: 2 channels, kernel 3, a block of dilation 2, 3 classes - channel 0 hears band 0, channel 1 band 1
const INPUT = new Array(2 * BANDS * 3).fill(0);
INPUT[(0 * BANDS + 0) * 3 + 1] = 1;
INPUT[(1 * BANDS + 1) * 3 + 1] = 1;
const WEIGHTS = {
    'input.weight': [[2, BANDS, 3], INPUT],
    'blocks.0.depthwise.weight': [[2, 3], [0, 1, 0, 0, 1, 0]],
    'blocks.0.pointwise.weight': [[2, 2], [1, 0, 0, 1]],
    'output.weight': [[3, 2], [0, 0, 1, 0, 0, 1]]
};
const BIASES = {
    'input.bias': [[2], [0, 0]],
    'blocks.0.pointwise.bias': [[2], [0, 0]],
    'output.bias': [[3], [0, 0, 0]]
};

function smallNetwork() {
    return safetensors({...WEIGHTS, ...BIASES}, {'channels': '2', 'dilations': '[2]'});
}


// The small network, its weights quantized to 4 bits - each row's groups of 32 scaled 1, 0.5, 0.25, 1, ... (each 1 the
// integer 1, 2, or 4, stored plus 7)
function quantizedNetwork() {
    const tensors = {...BIASES};
    for (const [name, [shape, values]] of Object.entries(WEIGHTS)) {
        const width = values.length / shape[0];
        const rowGroups = Math.ceil(width / 32);
        const scales = Array.from({'length': shape[0] * rowGroups}, (_unused, group) => [1, 0.5, 0.25][group % 3]);
        const integers = values.map((value, ix) => {
            const group = Math.floor(ix / width) * rowGroups + Math.floor((ix % width) / 32);
            return value / scales[group] + 7;
        });
        const packed = pack(integers, 4);
        tensors[name] = [[packed.length], packed, 'U8'];
        tensors[`${name}.scales`] = [[scales.length], scales, 'F16'];
    }
    const shapes = Object.fromEntries(Object.entries(WEIGHTS).map(([name, [shape]]) => [name, shape]));
    return safetensors(tensors, {'channels': '2', 'dilations': '[2]', 'bits': '4', 'shapes': JSON.stringify(shapes)});
}


test('parseSafetensors', () => {
    const {tensors, metadata} = parseSafetensors(safetensors({'a': [[2], [1, 2]], 'b': [[1, 1], [3]]}, {'x': 'y'}));
    assert.deepEqual(metadata, {'x': 'y'});
    assert.deepEqual(tensors.a.shape, [2]);
    assert.deepEqual([...tensors.a.data], [1, 2]);
    assert.deepEqual([...tensors.b.data], [3]);
    assert.throws(() => parseSafetensors(safetensors({'a': [[1], [1n], 'I64']}, {})), /a: dtype I64, not F32, F16, or U8/);
    const mixed = parseSafetensors(safetensors({'a': [[2], [0.5, -2], 'F16'], 'b': [[3], [1, 2, 255], 'U8']}, {}));
    assert.deepEqual([...mixed.tensors.a.data], [0.5, -2]);
    assert.deepEqual([...mixed.tensors.b.data], [1, 2, 255]);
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


test('Hearer, quantized weights', () => {
    const frames = new Float32Array(4 * BANDS).map((_unused, ix) => Math.sin(ix));
    const quantized = new Hearer(quantizedNetwork()).logProbs(frames, 4);
    const float = new Hearer(smallNetwork()).logProbs(frames, 4);
    assert.deepEqual([...quantized], [...float]);
});
