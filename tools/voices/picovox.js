// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// PicoVox (MIT) - its voices, each clip in one of its styles, at a random rate. A voice source (tools/speech.js).

import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads';
import {availableParallelism} from 'node:os';
import {synthesize} from 'picovox';
import {wavBytes} from '../wav.js';
import {writeFileSync} from 'node:fs';


const STYLES = [
    'neutral', 'neutral', 'neutral', 'dialogue', 'exclaim', 'soft', 'happy', 'sad', 'angry', 'fearful', 'disgusted', 'shouting', 'whisper'
];


// A worker thread: speak its clips, and post as each is done
if (!isMainThread) {
    for (const clip of workerData.clips) {
        const {samples} = await synthesize(clip.speak, {'voice': clip.voice, 'style': clip.style, 'rate': clip.rate, 'sampleRate': 16000});
        writeFileSync(clip.file, wavBytes(samples, 16000));
        parentPort.postMessage(null);
    }
}


export default {
    'engine': 'picovox',
    'voices': ['male', 'female', 'sarah', 'helen', 'amy', 'kate', 'grace', 'james', 'robert', 'michael', 'david', 'thomas'],
    'heldOut': new Set(),
    'clips': 300,

    clip(rng) {
        const style = STYLES[Math.floor(rng() * STYLES.length)];
        return {style, 'rate': 0.8 + 0.5 * rng()};
    },

    // In worker threads
    async speak(clips, progress) {
        const jobs = Math.min(clips.length, Math.max(1, availableParallelism() - 4));
        await Promise.all(Array.from({'length': jobs}, (_unused, index) => new Promise((resolve, reject) => {
            const workerClips = clips.filter((_clip, ix) => ix % jobs === index).
                map(({file, voice, style, rate, speak}) => ({file, voice, style, rate, speak}));
            const worker = new Worker(new URL(import.meta.url), {'workerData': {'clips': workerClips}});
            worker.on('message', () => progress());
            worker.on('error', reject);
            worker.on('exit', resolve);
        })));
    }
};
