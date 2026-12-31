// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {network, tempDir} from '../helpers.js';
import {strict as assert} from 'node:assert';
import kokoro from '../../tools/voices/kokoro.js';
import {pathToFileURL} from 'node:url';
import {readWav} from '../../tools/wav.js';
import test from 'node:test';


const REVISION = 'https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/';

// The model's files - its symbols' tokens, and two voices: each style (256 values, by the token count) its row's number,
// the second voice's 10 more
const TOKENIZER = JSON.stringify({'model': {'vocab': {'a': 5, 'b': 6, '.': 7}}});
const styles = (first) => new Uint8Array(Float32Array.from({'length': 3 * 256}, (_unused, ix) => first + Math.floor(ix / 256)).buffer);
const FILES = {
    [`${REVISION}onnx/model.onnx`]: ['the model'],
    [`${REVISION}tokenizer.json`]: [TOKENIZER],
    [`${REVISION}voices/af_heart.bin`]: [styles(0)],
    [`${REVISION}voices/bm_lewis.bin`]: [styles(10)]
};


// An ONNX Runtime in place of the real one: its session writes its inputs to <model>.<tokens>.json, and its output is 0.1 s
// of the speed's quarter - its directory's URL
function writeRuntime(dir) {
    mkdirSync(`${dir}/runtime/node_modules/onnxruntime-node`, {'recursive': true});
    writeFileSync(`${dir}/runtime/node_modules/onnxruntime-node/index.js`, `
const {readFileSync, writeFileSync} = require('node:fs');
class Tensor {
    constructor(type, data, dims) {
        Object.assign(this, {type, data, dims});
    }
}
const create = async (path, options) => ({
    'outputNames': ['waveform'],
    async run(inputs) {
        const plain = Object.fromEntries(Object.entries(inputs).map(
            ([name, {type, data, dims}]) => [name, {type, 'data': Array.from(data, Number), dims}]
        ));
        const model = readFileSync(path, 'utf8');
        writeFileSync(\`\${path}.\${plain.input_ids.data.join('-')}.json\`, JSON.stringify({model, options, 'inputs': plain}));
        return {'waveform': new Tensor('float32', new Float32Array(2400).fill(inputs.speed.data[0] / 4), [1, 2400])};
    }
});
module.exports = {Tensor, 'InferenceSession': {create}};
`);
    return pathToFileURL(`${dir}/runtime/`).href;
}


test('kokoro, its voices', () => {
    assert.equal(kokoro.engine, 'kokoro');
    assert.equal(new Set(kokoro.voices).size, 28);
    assert.ok([...kokoro.heldOut].every((voice) => kokoro.voices.includes(voice)));
});


test('kokoro.clip', () => {
    assert.deepEqual(kokoro.clip(() => 0), {'style': null, 'rate': 0.9});
    assert.deepEqual(kokoro.clip(() => 0.5), {'style': null, 'rate': 1.025});
});


test('kokoro.pronounce', () => {
    // The vowels with their stress - "the" and "banana"'s first and last (AH unstressed), "cup" (stressed), "better" and "bird" (ER)
    assert.deepEqual(kokoro.pronounce('the cat'), {'phones': 'DH AH | K AE T', 'speak': 'ðə kˈæt.'});
    assert.deepEqual(kokoro.pronounce('banana'), {'phones': 'B AH N AE N AH', 'speak': 'bənˈænə.'});
    assert.deepEqual(kokoro.pronounce('cup'), {'phones': 'K AH P', 'speak': 'kˈʌp.'});
    assert.deepEqual(kokoro.pronounce('better bird'), {'phones': 'B EH T ER | B ER D', 'speak': 'bˈɛtəɹ bˈɜɹd.'});

    // A vowel with secondary stress
    assert.equal(kokoro.pronounce('butterfly').speak, 'bˈʌtəɹflˌI.');
});


test('kokoro.speak', async (context) => {
    const dir = tempDir(context);
    const requests = network(context, structuredClone(FILES));
    const clips = [
        {'file': `${dir}/one.wav`, 'path': 'one.wav', 'voice': 'af_heart', 'rate': 1, 'speak': 'a'},
        {'file': `${dir}/two.wav`, 'path': 'two.wav', 'voice': 'bm_lewis', 'rate': 1.5, 'speak': 'abba.'}
    ];
    let done = 0;
    const progress = () => {
        done += 1;
    };
    const runtime = writeRuntime(dir);
    await kokoro.speak(clips, progress, dir, runtime);
    assert.equal(done, 2);
    assert.deepEqual(requests.map(([url]) => url), Object.keys(FILES));

    // Each clip's inputs: its tokens between zeros, its voice's style for that many (its last, for more), and its rate
    const inputs = (tokens) => JSON.parse(readFileSync(`${dir}/models/kokoro/onnx/model.onnx.${tokens}.json`, 'utf8'));
    assert.deepEqual(inputs('0-5-0'), {
        'model': 'the model',
        'options': {'intraOpNumThreads': 1},
        'inputs': {
            'input_ids': {'type': 'int64', 'data': [0, 5, 0], 'dims': [1, 3]},
            'style': {'type': 'float32', 'data': new Array(256).fill(1), 'dims': [1, 256]},
            'speed': {'type': 'float32', 'data': [1], 'dims': [1]}
        }
    });
    const {input_ids: ids, style, speed} = inputs('0-5-6-6-5-7-0').inputs;
    assert.deepEqual(ids, {'type': 'int64', 'data': [0, 5, 6, 6, 5, 7, 0], 'dims': [1, 7]});
    assert.deepEqual(style.data, new Array(256).fill(12));
    assert.deepEqual(speed.data, [1.5]);

    // Its output, 0.1 s at 24 kHz, is written at 16 kHz
    for (const {file, rate} of clips) {
        const samples = readWav(file);
        assert.equal(samples.length, 1600);
        assert.ok(samples.slice(200, 1400).every((sample) => Math.abs(sample - rate / 4) < 0.01));
    }

    // More clips than threads, so a thread speaks more than one in a voice - the files are downloaded once
    const many = Array.from({'length': 130}, (_unused, ix) => ({...clips[0], 'file': `${dir}/many${ix}.wav`}));
    await kokoro.speak(many, progress, dir, runtime);
    assert.equal(done, 132);
    assert.equal(requests.length, 4);
    assert.ok(many.every(({file}) => readWav(file).length === 1600));
});


test('kokoro.speak, no clips', async (context) => {
    const requests = network(context, {});
    await kokoro.speak([], assert.fail, tempDir(context));
    assert.deepEqual(requests, []);
});


test('kokoro.speak, errors', async (context) => {
    const dir = tempDir(context);
    const responses = structuredClone(FILES);
    responses[`${REVISION}onnx/model.onnx`].unshift(404);
    network(context, responses);
    const clip = {'file': `${dir}/one.wav`, 'path': 'one.wav', 'voice': 'af_heart', 'rate': 1, 'speak': 'a☃'};
    const runtime = writeRuntime(dir);
    await assert.rejects(kokoro.speak([clip], assert.fail, dir, runtime), {'message': 'Kokoro: onnx/model.onnx: HTTP 404'});
    assert.ok(!existsSync(`${dir}/models`));

    // A symbol that isn't one of the model's
    await assert.rejects(kokoro.speak([clip], assert.fail, dir, runtime), {
        'message': 'Kokoro: "☃" isn\'t in its vocabulary (one.wav)'
    });
    assert.ok(!existsSync(clip.file));
});
