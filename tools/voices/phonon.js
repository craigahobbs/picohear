// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// Phonon - a local text-to-speech model, through Ollama's speech endpoint (Apache 2.0, its model and voices): its English
// voices - its standard British and American voices, and its characters. A voice source (tools/speech.js).
//
// Its checkpoint is pinned by its digest (ollama list's ID, as PicoVox pins it): that checkpoint and its voices are Apache
// 2.0 (ollama show phonon --license) - another checkpoint may not be, so it doesn't speak with another.

import {Buffer} from 'node:buffer';
import {resample} from '../../lib/resample.js';
import {wavBytes} from '../wav.js';
import {writeFileSync} from 'node:fs';


const OLLAMA = 'http://localhost:11434';
const MODEL = 'phonon:latest';
const DIGEST = '58f58601e4e8';


// Check that Ollama's Phonon is the pinned checkpoint
async function checkModel() {
    const response = await fetch(`${OLLAMA}/api/tags`);
    if (!response.ok) {
        throw new Error(`Phonon: HTTP ${response.status} ${await response.text()}`);
    }
    const {models} = await response.json();
    const digest = models.find((model) => model.name === MODEL)?.digest;
    if (!digest?.startsWith(DIGEST)) {
        throw new Error(`Phonon: Ollama's ${MODEL} is ${digest?.slice(0, DIGEST.length) ?? 'not installed'}, not the pinned ${DIGEST}`);
    }
}


// A 16-bit mono WAV's samples (its data chunk to the end - Phonon's streamed WAV has no data size)
function wavSamples(bytes) {
    const sampleRate = bytes.readUInt32LE(24);
    const data = bytes.indexOf('data', 12) + 8;
    const samples = new Float32Array((bytes.length - data) >> 1);
    for (let ix = 0; ix < samples.length; ix += 1) {
        samples[ix] = bytes.readInt16LE(data + 2 * ix) / 32768;
    }
    return {samples, sampleRate};
}


// Speak a clip - its 24 kHz speech at 16 kHz
async function speech(clip) {
    for (let attempt = 1; ; attempt += 1) {
        const response = await fetch(`${OLLAMA}/v1/audio/speech`, {
            'method': 'POST',
            'body': JSON.stringify({'model': MODEL, 'voice': clip.voice, 'input': clip.speak})
        });
        if (response.ok) {
            const {samples, sampleRate} = wavSamples(Buffer.from(await response.arrayBuffer()));
            if (sampleRate !== 24000) {
                throw new Error(`Phonon's sample rate is ${sampleRate}, not 24000`);
            }
            return resample(samples, sampleRate);
        }
        if (attempt === 4) {
            throw new Error(`Phonon: HTTP ${response.status} ${await response.text()}`);
        }
        await new Promise((resolve) => {
            setTimeout(resolve, 2000 * attempt);
        });
    }
}


export default {
    'engine': 'phonon',
    'voices': [
        'Maeve', 'Freya', 'Pippa', 'Elodie-Rose', 'Imogen', 'Lottie', 'Bryony', 'Alfie', 'Hugh', 'Edwin', 'Spencer', 'Toby',
        'Teddy', 'Zoey', 'Juniper', 'Everly', 'Harper', 'Hadley', 'Delia', 'Easton', 'Micah', 'Trevor', 'Russell', 'Preston',
        'Miles', 'Azgorath', 'Captain Silas Blackwater', 'Fairy Godmother', 'Fennick the Young Elf', 'Grub the Ogre',
        'Master Aldric', 'Morwenna of the Deep', 'Old Mortlake', 'Sir Bramwell', 'The Snow Queen', 'The Thing Under the Stairs',
        'Vyrmathrax the Ancient'
    ],
    'heldOut': new Set(['Bryony', 'Teddy']),
    'clips': 400,

    // Two requests at a time - by the pinned checkpoint
    async speak(clips, progress) {
        if (clips.length === 0) {
            return;
        }
        await checkModel();
        const queue = [...clips];
        await Promise.all(Array.from({'length': 2}, async () => {
            while (queue.length > 0) {
                const clip = queue.shift();
                writeFileSync(clip.file, wavBytes(await speech(clip), 16000));
                progress();
            }
        }));
    }
};
