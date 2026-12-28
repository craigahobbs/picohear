// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {logged, runTool, tempDir} from '../helpers.js';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {readWav, wavBytes} from '../../tools/wav.js';
import {strict as assert} from 'node:assert';
import {main} from '../../tools/people.js';
import test from 'node:test';


// The people's utterances - tools/librispeech.js's, of two subsets
const UTTERANCES = {
    'train-clean-100': [
        {'speaker': '19', 'id': '19-198-0000', 'flac': '/speech/19-198-0000.flac', 'text': 'a cat'},
        {'speaker': '26', 'id': '26-495-0000', 'flac': '/speech/26-495-0000.flac', 'text': 'at'}
    ],
    'dev-clean': [{'speaker': '84', 'id': '84-121-0000', 'flac': '/speech/84-121-0000.flac', 'text': 'cat'}]
};

// Their manifest - each clip's audio (as converted, below) half a second
const MANIFEST = `\
{"path":"train-clean-100/19/19-198-0000.wav","split":"train","voice":"librispeech-19","text":"a cat","phones":"the phones of a cat",\
"seconds":0.5}
{"path":"train-clean-100/26/26-495-0000.wav","split":"train","voice":"librispeech-26","text":"at","phones":"the phones of at",\
"seconds":0.5}
{"path":"dev-clean/84/84-121-0000.wav","split":"dev","voice":"librispeech-84","text":"cat","phones":"the phones of cat","seconds":0.5}
`;


// A tools/librispeech.js of those utterances - and each FLAC file converted
function source(utterances) {
    const converted = [];
    return {
        converted,
        'utterances': (subset) => Promise.resolve(utterances[subset]),
        'label': (text) => ({text, 'phones': `the phones of ${text}`}),
        'convert': (flac, path) => {
            converted.push(flac);
            writeFileSync(path, wavBytes(new Float32Array(8000), 16000));
            return Promise.resolve();
        }
    };
}


test('people', async (context) => {
    const dir = tempDir(context);
    const output = logged(context);

    // The second clip is converted already
    const people = source(UTTERANCES);
    mkdirSync(`${dir}/train-clean-100/26`, {'recursive': true});
    writeFileSync(`${dir}/train-clean-100/26/26-495-0000.wav`, wavBytes(new Float32Array(8000).fill(0.5), 16000));
    await main([dir], people);
    assert.deepEqual(people.converted.sort(), ['/speech/19-198-0000.flac', '/speech/84-121-0000.flac']);
    assert.equal(readWav(`${dir}/train-clean-100/26/26-495-0000.wav`)[0], 0.5);
    assert.equal(readFileSync(`${dir}/clips.jsonl`, 'utf8'), MANIFEST);
    assert.deepEqual(output, ['3 clips, 2 to convert', `${dir}/clips.jsonl: train 2 clips, dev 1 clips`]);
});


test('people, each 5000 clips converted', async (context) => {
    const dir = tempDir(context);
    const output = logged(context);

    // (One utterance, over and over)
    const [utterance] = UTTERANCES['dev-clean'];
    const people = source({'train-clean-100': new Array(5001).fill(utterance), 'dev-clean': []});
    await main([dir], people);
    assert.equal(people.converted.length, 5001);
    assert.deepEqual(output, ['5001 clips, 5001 to convert', '  5000 converted', `${dir}/clips.jsonl: train 5001 clips, dev 0 clips`]);
});


test('people, a clip that isn\'t a WAV file', async (context) => {
    const dir = tempDir(context);
    logged(context);
    const convert = (_flac, path) => Promise.resolve(writeFileSync(path, new Uint8Array(12)));
    await assert.rejects(main([dir], {...source(UTTERANCES), convert}), {
        'message': `${dir}/train-clean-100/19/19-198-0000.wav: no data chunk`
    });
});


test('people, the command line', async (context) => {
    const dir = tempDir(context);
    const result = await runTool('people.js', [dir], {'./librispeech.js': `
        import {writeFileSync} from 'node:fs';
        import {wavBytes} from '${new URL('../../tools/wav.js', import.meta.url)}';
        export const utterances = async (subset) => (${JSON.stringify(UTTERANCES)})[subset];
        export const label = (text) => ({text, 'phones': 'the phones of ' + text});
        export const convert = async (flac, path) => writeFileSync(path, wavBytes(new Float32Array(8000), 16000));
    `});
    assert.deepEqual(result, {
        'status': 0, 'stdout': `3 clips, 3 to convert\n${dir}/clips.jsonl: train 2 clips, dev 1 clips\n`, 'stderr': ''
    });
    assert.equal(readFileSync(`${dir}/clips.jsonl`, 'utf8'), MANIFEST);
});
