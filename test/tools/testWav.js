// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {readWav, wavBytes} from '../../tools/wav.js';
import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {tempDir} from '../helpers.js';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


test('wavBytes', () => {
    const bytes = wavBytes([0, 0.5, -1, 1, 2, -2], 24000);
    assert.equal(bytes.length, 44 + 12);
    assert.equal(bytes.toString('latin1', 0, 4), 'RIFF');
    assert.equal(bytes.readUInt32LE(4), bytes.length - 8);
    assert.equal(bytes.toString('latin1', 8, 16), 'WAVEfmt ');

    // The format: 16 bytes, PCM, mono, the sample rate, bytes a second, bytes a sample, and bits a sample
    assert.deepEqual([bytes.readUInt32LE(16), bytes.readUInt16LE(20), bytes.readUInt16LE(22)], [16, 1, 1]);
    assert.deepEqual([bytes.readUInt32LE(24), bytes.readUInt32LE(28)], [24000, 48000]);
    assert.deepEqual([bytes.readUInt16LE(32), bytes.readUInt16LE(34)], [2, 16]);

    // The samples - those past -1 and 1 clipped
    assert.equal(bytes.toString('latin1', 36, 40), 'data');
    assert.equal(bytes.readUInt32LE(40), 12);
    assert.deepEqual([...new Int16Array(new Uint8Array(bytes.subarray(44)).buffer)], [0, 16384, -32767, 32767, 32767, -32767]);
});


test('readWav', (context) => {
    const path = `${tempDir(context)}/clip.wav`;
    const bytes = wavBytes([0, 0.5, -0.25], 16000);
    const samples = [0, 16384 / 32768, -8192 / 32768];
    writeFileSync(path, bytes);
    assert.deepEqual([...readWav(path)], samples);

    // Another chunk before the samples (as afconvert writes one)
    const filler = Buffer.from('FLLR\x04\0\0\0\x01\x02\x03\x04', 'latin1');
    writeFileSync(path, Buffer.concat([bytes.subarray(0, 36), filler, bytes.subarray(36)]));
    assert.deepEqual([...readWav(path)], samples);

    // A data chunk that says it's longer than the file
    const long = Buffer.from(bytes);
    long.writeUInt32LE(0xffffffff, 40);
    writeFileSync(path, long);
    assert.deepEqual([...readWav(path)], samples);

    // No data chunk
    writeFileSync(path, bytes.subarray(0, 36));
    assert.throws(() => readWav(path), {'message': `${path}: no data chunk`});
});
