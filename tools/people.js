// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The people's speech: LibriSpeech's train-clean-100 (251 people, 100 hours) to train on, and its dev-clean (40 other
// people) to choose the best epoch and tune the decoder by - as 16 kHz WAV files, labeled as the training speech is
// (tools/librispeech.js). The test set's people (test-clean, tools/testset.js) are others again.
//
//     node tools/people.js <out directory>
//
// The manifest, <out directory>/clips.jsonl - each line {"path", "split" ("train" or "dev"), "voice", "text", "phones",
// "seconds"}

import * as librispeech from './librispeech.js';
import {closeSync, existsSync, mkdirSync, openSync, readSync, writeFileSync} from 'node:fs';
import {Buffer} from 'node:buffer';
import process from 'node:process';


// A WAV file's duration, seconds - its data chunk's size (16-bit mono, 16 kHz)
function wavSeconds(path) {
    const header = Buffer.alloc(8192);
    const file = openSync(path, 'r');
    const size = readSync(file, header, 0, header.length, 0);
    closeSync(file);
    for (let offset = 12; offset + 8 <= size; offset += 8 + header.readUInt32LE(offset + 4)) {
        if (header.toString('ascii', offset, offset + 4) === 'data') {
            return header.readUInt32LE(offset + 4) / 2 / 16000;
        }
    }
    throw new Error(`${path}: no data chunk`);
}


// Main - source is tools/librispeech.js
export async function main([outDir], source = librispeech) {
    const clips = [];
    for (const [subset, split] of [['train-clean-100', 'train'], ['dev-clean', 'dev']]) {
        for (const {speaker, id, flac, text} of await source.utterances(subset)) {
            clips.push({'path': `${subset}/${speaker}/${id}.wav`, split, 'voice': `librispeech-${speaker}`, flac, ...source.label(text)});
        }
    }

    // Convert the missing clips, eight at a time
    const queue = clips.filter((clip) => !existsSync(`${outDir}/${clip.path}`));
    console.log(`${clips.length} clips, ${queue.length} to convert`);
    let done = 0;
    await Promise.all(Array.from({'length': 8}, async () => {
        while (queue.length > 0) {
            const clip = queue.shift();
            const path = `${outDir}/${clip.path}`;
            mkdirSync(path.slice(0, path.lastIndexOf('/')), {'recursive': true});
            await source.convert(clip.flac, path);
            done += 1;
            if (done % 5000 === 0) {
                console.log(`  ${done} converted`);
            }
        }
    }));

    // The manifest
    const lines = clips.map(
        ({'flac': _flac, ...clip}) => JSON.stringify({...clip, 'seconds': Number(wavSeconds(`${outDir}/${clip.path}`).toFixed(3))})
    );
    writeFileSync(`${outDir}/clips.jsonl`, `${lines.join('\n')}\n`);
    const count = (split) => clips.filter((clip) => clip.split === split).length;
    console.log(`${outDir}/clips.jsonl: train ${count('train')} clips, dev ${count('dev')} clips`);
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
