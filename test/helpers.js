// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The tests' shared helpers

import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {BANDS} from '../lib/features.js';
import {Buffer} from 'node:buffer';
import {PHONES} from '../lib/decoder.js';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import process from 'node:process';
import {tmpdir} from 'node:os';


// A safetensors file's bytes - tensors {name: [shape, values, dtype (default F32)]}
const DTYPES = {'F32': Float32Array, 'F16': Float16Array, 'U8': Uint8Array, 'I64': BigInt64Array};

export function safetensors(tensors, metadata) {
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


// A small network: 2 channels, kernel 3, a block of dilation 2, 3 classes - channel 0 hears band 0, channel 1 band 1, and
// what the two average scales channel 0 up and channel 1 down
const INPUT = new Array(2 * BANDS * 3).fill(0);
INPUT[(0 * BANDS + 0) * 3 + 1] = 1;
INPUT[(1 * BANDS + 1) * 3 + 1] = 1;
export const NETWORK_WEIGHTS = {
    'input.weight': [[2, BANDS, 3], INPUT],
    'blocks.0.depthwise.weight': [[2, 3], [0, 1, 0, 0, 1, 0]],
    'blocks.0.pointwise.weight': [[2, 2], [1, 0, 0, 1]],
    'blocks.0.squeeze.weight': [[1, 2], [1, 1]],
    'blocks.0.excite.weight': [[2, 1], [1, -1]],
    'output.weight': [[3, 2], [0, 0, 1, 0, 0, 1]]
};
export const NETWORK_BIASES = {
    'input.bias': [[2], [0, 0]],
    'blocks.0.pointwise.bias': [[2], [0, 0]],
    'blocks.0.squeeze.bias': [[1], [-1]],
    'blocks.0.excite.bias': [[2], [0, 1]],
    'output.bias': [[3], [0, 0, 0]]
};

export function smallNetwork() {
    return safetensors({...NETWORK_WEIGHTS, ...NETWORK_BIASES}, {'channels': '2', 'dilations': '[2]'});
}


// A network that hears two tones, as AA (1000 Hz) and AE (6000 Hz) - its 40 classes the decoder's
export function toneNetwork() {
    const input = new Array(2 * BANDS * 3).fill(0);
    input[(0 * BANDS + 26) * 3 + 1] = 1;
    input[(1 * BANDS + 73) * 3 + 1] = 1;
    const output = new Array(40 * 2).fill(0);
    output[1 * 2 + 0] = 1;
    output[2 * 2 + 1] = 1;
    const tensors = {
        ...NETWORK_WEIGHTS, ...NETWORK_BIASES, 'input.weight': [[2, BANDS, 3], input], 'output.weight': [[40, 2], output],
        'output.bias': [[40], [1, ...new Array(39).fill(0)]]
    };
    return safetensors(tensors, {'channels': '2', 'dilations': '[2]'});
}


// The audio of tones, 0.1 s each - by their frequencies (0 is silence)
export function tones(...frequencies) {
    return Float32Array.from({'length': 1600 * frequencies.length}, (_unused, ix) => (
        0.5 * Math.sin(2 * Math.PI * frequencies[Math.floor(ix / 1600)] * ix / 16000)
    ));
}


// A small word list: "a", "cat", "at", "two" and "too" (homophones), and "tutor" (T UW T ER - "two" is its start)
export const WORDS = {
    'words': ['a', 'cat', 'at', 'two', 'too', 'tutor'],
    'phones': ['AH', 'K AE T', 'AE T', 'T UW', 'T UW', 'T UW T ER'],
    'unigrams': [-1, -2, -2, -3, -3, -4, -1],
    'backoffs': {'6': -0.5, '0': -0.5},
    'bigrams': {'6': [[0, -0.2]], '0': [[3, -0.1], [1, -0.3]]}
};


// Frames that say phones ('-' is a blank) - each frame's phone 90% likely
export function frames(...phones) {
    const out = new Float32Array(phones.length * 40).fill(Math.log(0.1 / 39));
    for (const [ix, phone] of phones.entries()) {
        out[ix * 40 + (phone === '-' ? 0 : PHONES.indexOf(phone) + 1)] = Math.log(0.9);
    }
    return out;
}


// A temporary directory, removed after the test
export function tempDir(context) {
    const dir = mkdtempSync(join(tmpdir(), 'picohear-'));
    context.after(() => rmSync(dir, {'recursive': true}));
    return dir;
}


// What a test's code writes with console.log - the lines, as they're written
export function logged(context) {
    const lines = [];
    context.mock.method(console, 'log', (line) => {
        lines.push(line);
    });
    return lines;
}


// The network - each URL's responses, in order (its bytes or text, or an HTTP error's status): the requests made, each
// [URL, options]
export function network(context, responses) {
    const requests = [];
    context.mock.method(globalThis, 'fetch', (url, options) => {
        requests.push([url, options]);
        const response = responses[url].shift();
        return Promise.resolve(typeof response === 'number' ? new Response('the error', {'status': response}) : new Response(response));
    });
    return requests;
}


// Timers that fire at once - their delays
export function instantTimers(context) {
    const delays = [];
    context.mock.method(globalThis, 'setTimeout', (callback, delay) => {
        delays.push(delay);
        Promise.resolve().then(callback);
    });
    return delays;
}


// Run a tool's command line (tools/<tool> - a process of its own): its exit status and output. stubs are modules in
// place of the tool's imports - what can't run in a test - by the import's specifier.
export function runTool(tool, args, stubs = {}) {
    const url = new URL(`../tools/${tool}`, import.meta.url);
    const moduleURL = (source) => `data:text/javascript,${encodeURIComponent(source)}`;
    const urls = Object.fromEntries(Object.entries(stubs).map(([specifier, source]) => [specifier, moduleURL(source)]));
    const hooks = moduleURL(`
        import {registerHooks} from 'node:module';
        const urls = ${JSON.stringify(urls)};
        registerHooks({'resolve': (specifier, context, nextResolve) => (
            context.parentURL === ${JSON.stringify(url.href)} && specifier in urls ?
                {'url': urls[specifier], 'shortCircuit': true} : nextResolve(specifier, context)
        )});
    `);
    return new Promise((resolve) => {
        execFile(process.execPath, ['--import', hooks, url.pathname, ...args], (error, stdout, stderr) => {
            resolve({'status': error === null ? 0 : error.code, stdout, stderr});
        });
    });
}


// The hash that names a phrase's clip, and a sentence
export const textHash = (text) => createHash('sha256').update(text).digest('hex').slice(0, 16);


// Write a measurement set's saved outputs (<prefix>.json and <prefix>.bin, as tools/hear.js writes them) - each clip
// {path, text, logProbs}
export function writeOutputs(prefix, clips) {
    writeFileSync(`${prefix}.json`, JSON.stringify(clips.map(({path, text, logProbs}) => (
        {path, 'voice': 'Karen', text, 'frames': logProbs.length / 40}
    ))));
    writeFileSync(`${prefix}.bin`, Buffer.concat(clips.map(({logProbs}) => Buffer.from(logProbs.buffer))));
}


// Write a site as voice-commands is laid out: its commands (as compiled - its compiler returns them as they are), its
// dev cases, and a matcher that matches a command's text exactly, in its context and question - the site's URL
export function writeSite(dir, {commands, expect, bank}) {
    const files = {
        'package.json': JSON.stringify({'type': 'module'}),
        'demo/commands.json': JSON.stringify({commands, expect}),
        'test/bank-dev.json': JSON.stringify(bank),
        'tools/compileCommands.js': 'export const compileCommands = (tree) => tree;\n',
        'lib/chooser.js': `
export class CommandChooser {
    constructor({commands}) {
        this.commands = commands;
    }

    setContext(context, question) {
        this.active = this.commands.filter((command) => (command.parent ?? null) === context && (command.question ?? null) === question);
    }

    matchText(text) {
        return this.active.find((command) => command.text === text) ?? null;
    }
}
`
    };
    for (const [path, text] of Object.entries(files)) {
        mkdirSync(join(dir, path, '..'), {'recursive': true});
        writeFileSync(join(dir, path), text);
    }
    return pathToFileURL(`${dir}/`);
}
