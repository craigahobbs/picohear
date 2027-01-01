// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {SILENCE, logMel} from '../../lib/features.js';
import {logged, runTool, tempDir, toneNetwork, tones} from '../helpers.js';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {readWav, wavBytes} from '../../tools/wav.js';
import {Hearer} from '../../lib/model.js';
import {strict as assert} from 'node:assert';
import {main} from '../../tools/hear.js';
import test from 'node:test';


// The clips - three of the set "dev", one of another
const CLIPS = [
    {'path': 'dev/one.wav', 'set': 'dev', 'voice': 'Karen', 'text': 'one', 'tones': [0, 1000, 6000, 0]},
    {'path': 'other/two.wav', 'set': 'other', 'voice': 'Karen', 'text': 'two', 'tones': [1000]},
    {'path': 'dev/three.wav', 'set': 'dev', 'voice': 'Tessa', 'text': 'three', 'tones': [6000, 0]},
    {'path': 'dev/four.wav', 'set': 'dev', 'voice': 'Karen', 'text': 'four', 'tones': [1000, 6000, 1000]}
];
const DEV = CLIPS.filter(({set}) => set === 'dev');


// Write the network, the manifest, and its clips - the arguments (a set's outputs, to <dir>/out)
function writeFiles(dir, set = 'dev') {
    writeFileSync(`${dir}/network.safetensors`, toneNetwork());
    for (const clip of CLIPS) {
        mkdirSync(`${dir}/${clip.set}`, {'recursive': true});
        writeFileSync(`${dir}/${clip.path}`, wavBytes(tones(...clip.tones), 16000));
    }
    writeFileSync(`${dir}/clips.jsonl`, `${CLIPS.map(({'tones': _tones, ...clip}) => JSON.stringify(clip)).join('\n')}\n`);
    return [`${dir}/network.safetensors`, `${dir}/clips.jsonl`, 'set', set, `${dir}/out`];
}


// The outputs written - each clip's {path, voice, text, logProbs}
function readOutputs(dir) {
    const values = new Float32Array(new Uint8Array(readFileSync(`${dir}/out.bin`)).buffer);
    let offset = 0;
    const clips = JSON.parse(readFileSync(`${dir}/out.json`, 'utf8')).map(({'frames': count, ...clip}) => {
        offset += count * 40;
        return {...clip, 'logProbs': [...values.subarray(offset - count * 40, offset)]};
    });
    assert.equal(offset, values.length);
    return clips;
}


// The log-probabilities of audio, by the package
function hear(audio) {
    const {frames, count} = logMel(audio, SILENCE);
    return [...new Hearer(toneNetwork()).logProbs(frames, count)];
}


// The clips' outputs expected - of the audio heard
const expected = (dir, clips) => clips.map(({path, voice, text}) => ({path, voice, text, 'logProbs': hear(readWav(`${dir}/${path}`))}));


test('hear', async (context) => {
    const dir = tempDir(context);
    const args = writeFiles(dir);
    const output = logged(context);

    // The outputs are the clips' in the manifest's order, however many workers hear them
    for (const option of [[], ['--jobs=1'], ['--jobs=2'], ['--jobs=8']]) {
        output.length = 0;
        await main([...args, ...option]);
        const outputs = readOutputs(dir);
        assert.deepEqual(outputs, expected(dir, DEV));
        assert.deepEqual(output, [`${dir}/out: 3 clips, ${outputs.reduce((sum, clip) => sum + clip.logProbs.length / 40, 0)} frames`]);
    }

    // The first two clips
    await main([...args, '--limit=2']);
    assert.deepEqual(readOutputs(dir), expected(dir, DEV.slice(0, 2)));
});


test('hear, with the lead-in', async (context) => {
    const dir = tempDir(context);
    logged(context);
    await main([...writeFiles(dir, 'other'), '--lead-in']);
    const [{logProbs}] = readOutputs(dir);

    // 0.1 s of speech, 0.3 s before and 0.5 s after, and the package's 0.1 s of silence: 16000 samples are 97 frames, so 49
    // outputs
    assert.equal(logProbs.length, 49 * 40);

    // The tone (AA, class 1) is heard at the speech alone - 0.4 s to 0.5 s, the 20th output to the 25th (a window is 32 ms)
    const tone = Array.from({'length': 49}, (_unused, ix) => {
        const output = logProbs.slice(ix * 40, (ix + 1) * 40);
        return output.indexOf(Math.max(...output)) === 1;
    });
    assert.ok(tone.slice(20, 24).every(Boolean));
    assert.ok(![...tone.slice(0, 18), ...tone.slice(26)].some(Boolean));

    // The noise is quiet, but isn't silence - silence's frames are the same, so its outputs are
    const outputs = Array.from({'length': 11}, (_unused, ix) => logProbs.slice((ix + 7) * 40, (ix + 8) * 40).join());
    assert.ok(new Set(outputs).size > 1);
});


test('hear, an error', async (context) => {
    const dir = tempDir(context);
    const [, ...args] = writeFiles(dir);
    await assert.rejects(main([`${dir}/missing.safetensors`, ...args]), {'code': 'ENOENT'});
});


test('hear, the command line', async (context) => {
    const dir = tempDir(context);
    const result = await runTool('hear.js', writeFiles(dir, 'other'));
    assert.deepEqual(result, {'status': 0, 'stdout': `${dir}/out: 1 clips, 9 frames\n`, 'stderr': ''});
    assert.deepEqual(readOutputs(dir), expected(dir, [CLIPS[1]]));
});
