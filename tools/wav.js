// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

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
