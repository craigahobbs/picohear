// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// LibriSpeech (https://www.openslr.org/12 - people reading LibriVox's audiobooks, CC BY 4.0): its subsets, downloaded
// (downloads/librispeech/), checked by their SHA-256, and unpacked; their utterances; and an utterance's FLAC as a 16
// kHz WAV file (afconvert - macOS only). Each clip is labeled as the training speech is (PicoVox's G2P).

import {createReadStream, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {loadG2p} from 'picovox/lib/g2p.js';
import {setPronouncer, textToPhrases} from 'picovox/lib/lexicon.js';
import {speechText} from 'picovox/lib/sentences.js';

const MIRROR = 'https://openslr.elda.org/resources/12';
const SUBSETS = {
    'test-clean': '39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23',
    'dev-clean': '76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3',
    'train-clean-100': 'd4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2'
};
const root = new URL('..', import.meta.url).pathname;
const {g2pModel} = await import('picovox/lib/models/g2pModel.js');
setPronouncer(await loadG2p(g2pModel));


/**
 * A text's words and phones, as tools/corpus.js labels the training speech
 *
 * @param {string} text - The text
 * @returns {{text: string, phones: string}} The lowercase words, and each word's phones (words separated by " | ")
 */
export function label(text) {
    const words = textToPhrases(speechText(text)).flatMap((phrase) => phrase.words);
    return {
        'text': words.map((word) => word.text.toLowerCase()).join(' '),
        'phones': words.map((word) => word.phones.map((phone) => phone.ph).join(' ')).join(' | ')
    };
}


/**
 * Run a command
 *
 * @param {string} command - The command
 * @param {string[]} args - Its arguments
 * @param {number} timeout - Its timeout, ms
 * @returns {Promise<void>}
 */
export function run(command, args, timeout) {
    return new Promise((resolve, reject) => {
        execFile(command, args, {timeout, 'maxBuffer': 1 << 26}, (error) => (error ? reject(error) : resolve()));
    });
}


/**
 * A LibriSpeech subset's utterances - downloaded, checked, and unpacked as needed
 *
 * @param {string} subset - The subset's name ("test-clean", "dev-clean", or "train-clean-100")
 * @returns {Promise<{speaker: string, id: string, flac: string, text: string}[]>} Its utterances, in order
 */
export async function utterances(subset) {
    const directory = `${root}downloads/librispeech`;
    const archive = `${directory}/${subset}.tar.gz`;
    mkdirSync(directory, {'recursive': true});
    if (!existsSync(archive)) {
        console.log(`downloading ${MIRROR}/${subset}.tar.gz`);
        const response = await fetch(`${MIRROR}/${subset}.tar.gz`);
        if (!response.ok) {
            throw new Error(`${MIRROR}/${subset}.tar.gz: ${response.status}`);
        }
        writeFileSync(`${archive}.tmp`, Buffer.from(await response.arrayBuffer()));
        renameSync(`${archive}.tmp`, archive);
    }
    const unpacked = `${directory}/LibriSpeech/${subset}`;
    if (!existsSync(unpacked)) {
        const hash = createHash('sha256');
        for await (const chunk of createReadStream(archive)) {
            hash.update(chunk);
        }
        const digest = hash.digest('hex');
        if (digest !== SUBSETS[subset]) {
            throw new Error(`${archive}: SHA-256 ${digest}, not ${SUBSETS[subset]}`);
        }
        await run('tar', ['-xzf', archive, '-C', directory], 1800000);
    }
    const out = [];
    for (const speaker of readdirSync(unpacked).sort()) {
        for (const chapter of readdirSync(`${unpacked}/${speaker}`).sort()) {
            for (const line of readFileSync(`${unpacked}/${speaker}/${chapter}/${speaker}-${chapter}.trans.txt`, 'utf8').trim().split('\n')) {
                const [id, ...words] = line.split(' ');
                out.push({speaker, id, 'flac': `${unpacked}/${speaker}/${chapter}/${id}.flac`, 'text': words.join(' ').toLowerCase()});
            }
        }
    }
    return out;
}


/**
 * Convert an utterance's FLAC to a 16 kHz WAV file
 *
 * @param {string} flac - The FLAC file
 * @param {string} path - The WAV file
 * @returns {Promise<void>}
 */
export async function convert(flac, path) {
    await run('afconvert', ['-f', 'WAVE', '-d', 'LEI16@16000', flac, `${path}.tmp.wav`], 60000);
    renameSync(`${path}.tmp.wav`, path);
}
