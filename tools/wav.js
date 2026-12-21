// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {Buffer} from 'node:buffer';
import {readFileSync} from 'node:fs';


// A 16-bit mono WAV file's samples, from -1 to 1
export function readWav(path) {
    const bytes = readFileSync(path);
    for (let offset = 12; offset + 8 <= bytes.length; offset += 8 + bytes.readUInt32LE(offset + 4)) {
        if (bytes.toString('ascii', offset, offset + 4) === 'data') {
            const size = Math.min(bytes.readUInt32LE(offset + 4), bytes.length - offset - 8);
            return Float32Array.from({'length': size >> 1}, (_unused, ix) => bytes.readInt16LE(offset + 8 + 2 * ix) / 32768);
        }
    }
    throw new Error(`${path}: no data chunk`);
}


// 16-bit mono WAV bytes
export function wavBytes(samples, sampleRate) {
    const bytes = Buffer.alloc(44 + 2 * samples.length);
    bytes.write('RIFF', 0);
    bytes.writeUInt32LE(36 + 2 * samples.length, 4);
    bytes.write('WAVEfmt ', 8);
    bytes.writeUInt32LE(16, 16);
    bytes.writeUInt16LE(1, 20);
    bytes.writeUInt16LE(1, 22);
    bytes.writeUInt32LE(sampleRate, 24);
    bytes.writeUInt32LE(2 * sampleRate, 28);
    bytes.writeUInt16LE(2, 32);
    bytes.writeUInt16LE(16, 34);
    bytes.write('data', 36);
    bytes.writeUInt32LE(2 * samples.length, 40);
    for (let ix = 0; ix < samples.length; ix += 1) {
        bytes.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[ix])) * 32767), 44 + 2 * ix);
    }
    return bytes;
}
