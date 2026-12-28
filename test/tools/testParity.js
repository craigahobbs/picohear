// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {logged, runTool, tempDir, toneNetwork, tones} from '../helpers.js';
import {readWav, wavBytes} from '../../tools/wav.js';
import {Hearer} from '../../lib/model.js';
import {strict as assert} from 'node:assert';
import {logMel} from '../../lib/features.js';
import {main} from '../../tools/parity.js';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


// Values as rows of a width
const rows = (values, width) => Array.from(
    {'length': values.length / width}, (_unused, ix) => [...values.subarray(ix * width, (ix + 1) * width)]
);


// Write the network, a clip of two tones - the second one twice, with silence between - and the clip's check file, the
// frames and log-probabilities the package's, changed by change(frames, logProbs) - the arguments
function writeFiles(dir, change = null) {
    const wav = `${dir}/clip.wav`;
    writeFileSync(`${dir}/network.safetensors`, toneNetwork());
    writeFileSync(wav, wavBytes(tones(0, 1000, 6000, 0, 6000, 0), 16000));
    const {frames, count} = logMel(readWav(wav));
    const logProbs = rows(new Hearer(toneNetwork()).logProbs(frames, count), 40);
    const check = {wav, 'frames': rows(frames, frames.length / count), logProbs};
    change?.(check);
    writeFileSync(`${dir}/check.json`, JSON.stringify(check));
    return [`${dir}/network.safetensors`, `${dir}/check.json`];
}


// 9600 samples are 57 windows of 512, 160 apart, and 29 outputs - 0.6 s
test('parity, the same', async (context) => {
    const files = writeFiles(tempDir(context));
    const output = logged(context);
    await main(files);
    assert.equal(output.length, 3);
    assert.match(output[0], /^frames: 57 \(PyTorch 57\), largest difference 0\.00e\+0 - \d+ ms$/);
    assert.match(output[1], /^log-probabilities: 29 \(PyTorch 29\), largest difference 0\.00e\+0 - \d+ ms for 0\.6 s of speech$/);
    assert.equal(output[2], 'greedy phones the same: AA AE AE');
});


test('parity, different', async (context) => {
    const files = writeFiles(tempDir(context), (check) => {
        check.frames[20][5] += 0.5;
        check.frames[21][5] -= 0.25;

        // The network's first output is AW (class 5), surely
        check.logProbs[0].fill(-100);
        check.logProbs[0][5] = 0;
    });
    const output = logged(context);
    await main(files);
    assert.match(output[0], /^frames: 57 \(PyTorch 57\), largest difference 5\.00e-1 - \d+ ms$/);
    assert.match(output[1], /, largest difference 9\.\d\de\+1 - /);
    assert.equal(output[2], 'greedy phones DIFFERENT: AA AE AE');
});


test('parity, the command line', async (context) => {
    const {status, stdout, stderr} = await runTool('parity.js', writeFiles(tempDir(context)));
    assert.deepEqual([status, stderr], [0, '']);
    assert.match(stdout, /^frames: 57 .*\nlog-probabilities: 29 .*\ngreedy phones the same: AA AE AE\n$/);
});
