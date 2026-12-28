// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// Kokoro (hexgrad/Kokoro-82M - Apache 2.0, its model and voices): its 28 English voices, American and British, through
// its ONNX export (onnx-community/Kokoro-82M-v1.0-ONNX) and ONNX Runtime (MIT - build/speech/, make speech). A voice
// source (tools/speech.js). Its files are downloaded at the pinned revision when it first speaks.
//
// It speaks phonemes, not text - each clip's words pronounced by PicoVox's G2P (as the corpus's phones, with their
// stress), in Kokoro's alphabet (misaki's American English) - so a clip's phones are what was said.

import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads';
import {existsSync, mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {setPronouncer, textToPhrases} from 'picovox/lib/lexicon.js';
import {Buffer} from 'node:buffer';
import {availableParallelism} from 'node:os';
import {createRequire} from 'node:module';
import {loadG2p} from 'picovox/lib/g2p.js';
import {resample} from '../../lib/resample.js';
import {wavBytes} from '../wav.js';


const REVISION = 'https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/';
const SAMPLE_RATE = 24000;
const RUNTIME = new URL('../../build/speech/', import.meta.url).href;

// The ARPAbet phones in misaki's alphabet - a vowel's stress mark (primary, secondary) before it
const CONSONANTS = {
    'B': 'b', 'CH': 'ʧ', 'D': 'd', 'DH': 'ð', 'F': 'f', 'G': 'ɡ', 'HH': 'h', 'JH': 'ʤ', 'K': 'k', 'L': 'l', 'M': 'm', 'N': 'n',
    'NG': 'ŋ', 'P': 'p', 'R': 'ɹ', 'S': 's', 'SH': 'ʃ', 'T': 't', 'TH': 'θ', 'V': 'v', 'W': 'w', 'Y': 'j', 'Z': 'z', 'ZH': 'ʒ'
};
const VOWELS = {
    'AA': 'ɑ', 'AE': 'æ', 'AO': 'ɔ', 'AW': 'W', 'AY': 'I', 'EH': 'ɛ', 'EY': 'A', 'IH': 'ɪ', 'IY': 'i', 'OW': 'O', 'OY': 'Y',
    'UH': 'ʊ', 'UW': 'u'
};
const STRESS = ['', 'ˈ', 'ˌ'];
function phoneme({ph, stress}) {
    if (ph in CONSONANTS) {
        return CONSONANTS[ph];
    }
    if (ph === 'AH') {
        return stress ? `${STRESS[stress]}ʌ` : 'ə';
    }
    if (ph === 'ER') {
        return stress ? `${STRESS[stress]}ɜɹ` : 'əɹ';
    }
    return `${STRESS[stress]}${VOWELS[ph]}`;
}


// PicoVox's G2P - the corpus's
if (isMainThread) {
    const {g2pModel} = await import('picovox/lib/models/g2pModel.js');
    setPronouncer(await loadG2p(g2pModel));
}


// Download a file (once) - its path
async function download(dir, file) {
    const path = `${dir}/${file}`;
    if (!existsSync(path)) {
        const response = await fetch(`${REVISION}${file}`);
        if (!response.ok) {
            throw new Error(`Kokoro: ${file}: HTTP ${response.status}`);
        }
        mkdirSync(path.slice(0, path.lastIndexOf('/')), {'recursive': true});
        writeFileSync(`${path}.tmp`, Buffer.from(await response.arrayBuffer()));
        renameSync(`${path}.tmp`, path);
    }
    return path;
}


// A worker thread: a session of its own (ONNX Runtime runs one at a time in a thread), one clip at a time - each clip's
// phonemes as token IDs (0 before and after), and its voice's style for that many tokens
if (!isMainThread) {
    const {dir, clips, runtime} = workerData;
    const ort = createRequire(new URL('index.js', runtime))('onnxruntime-node');
    const session = await ort.InferenceSession.create(`${dir}/onnx/model.onnx`, {'intraOpNumThreads': 1});
    const {vocab} = JSON.parse(readFileSync(`${dir}/tokenizer.json`, 'utf8')).model;
    const styles = {};
    for (const clip of clips) {
        const ids = [...clip.speak].map((symbol) => {
            if (!(symbol in vocab)) {
                throw new Error(`Kokoro: "${symbol}" isn't in its vocabulary (${clip.path})`);
            }
            return vocab[symbol];
        });
        if (!(clip.voice in styles)) {
            const bytes = readFileSync(`${dir}/voices/${clip.voice}.bin`);
            styles[clip.voice] = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length >> 2);
        }
        const style = styles[clip.voice];
        const row = Math.min(ids.length, style.length / 256 - 1);
        const output = await session.run({
            'input_ids': new ort.Tensor('int64', BigInt64Array.from([0, ...ids, 0], BigInt), [1, ids.length + 2]),
            'style': new ort.Tensor('float32', style.slice(256 * row, 256 * row + 256), [1, 256]),
            'speed': new ort.Tensor('float32', Float32Array.of(clip.rate), [1])
        });
        writeFileSync(clip.file, wavBytes(resample(output[session.outputNames[0]].data, SAMPLE_RATE), 16000));
        parentPort.postMessage(null);
    }
}


export default {
    'engine': 'kokoro',
    'voices': [
        'af_heart', 'af_alloy', 'af_aoede', 'af_bella', 'af_jessica', 'af_kore', 'af_nicole', 'af_nova', 'af_river', 'af_sarah',
        'af_sky', 'am_adam', 'am_echo', 'am_eric', 'am_fenrir', 'am_liam', 'am_michael', 'am_onyx', 'am_puck', 'am_santa',
        'bf_alice', 'bf_emma', 'bf_isabella', 'bf_lily', 'bm_daniel', 'bm_fable', 'bm_george', 'bm_lewis'
    ],
    'heldOut': new Set(['am_michael', 'bf_isabella']),
    'clips': 300,

    clip(rng) {
        return {'style': null, 'rate': 0.9 + 0.25 * rng()};
    },

    // A clip's words as said - its phones, and the phonemes it speaks
    pronounce(text) {
        const words = textToPhrases(text).flatMap((phrase) => phrase.words);
        return {
            'phones': words.map((word) => word.phones.map(({ph}) => ph).join(' ')).join(' | '),
            'speak': `${words.map((word) => word.phones.map(phoneme).join('')).join(' ')}.`
        };
    },

    // In worker threads - the model and voices downloaded to <out directory>/models/kokoro/ first. runtime is the directory
    // URL whose node_modules/ has ONNX Runtime.
    async speak(clips, progress, outDir, runtime = RUNTIME) {
        if (clips.length === 0) {
            return;
        }
        const dir = `${outDir}/models/kokoro`;
        await download(dir, 'onnx/model.onnx');
        await download(dir, 'tokenizer.json');
        for (const voice of new Set(clips.map((clip) => clip.voice))) {
            await download(dir, `voices/${voice}.bin`);
        }
        const jobs = Math.min(clips.length, Math.max(1, availableParallelism() - 4));
        await Promise.all(Array.from({'length': jobs}, (_unused, index) => new Promise((resolve, reject) => {
            const workerClips = clips.filter((_clip, ix) => ix % jobs === index).
                map(({file, path, voice, rate, speak}) => ({file, path, voice, rate, speak}));
            const worker = new Worker(new URL(import.meta.url), {'workerData': {dir, 'clips': workerClips, runtime}});
            worker.on('message', () => progress());
            worker.on('error', reject);
            worker.on('exit', resolve);
        })));
    }
};
