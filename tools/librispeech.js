// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// LibriSpeech (https://www.openslr.org/12 - people reading LibriVox's audiobooks, CC BY 4.0): its subsets, downloaded
// (downloads/librispeech/), checked by their SHA-256, and unpacked; their utterances; and an utterance's FLAC as a 16
// kHz WAV file (afconvert - macOS only). Each clip is labeled as the training speech is (PicoVox's G2P). And its
// language model text (https://www.openslr.org/11 - public domain), downloaded and checked the same way.

import {createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync, readdirSync, renameSync} from 'node:fs';
import {setPronouncer, textToPhrases} from 'picovox/lib/lexicon.js';
import {Readable} from 'node:stream';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {loadG2p} from 'picovox/lib/g2p.js';
import {pipeline} from 'node:stream/promises';
import {speechText} from 'picovox/lib/sentences.js';

const MIRROR = 'https://openslr.elda.org/resources';
const SUBSETS = {
    'test-clean': '39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23',
    'dev-clean': '76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3',
    'train-clean-100': 'd4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2'
};
const LM_TEXT_SHA256 = '927d47656638c2ca93566640e56bcbeb2aa4ca237b8490fe1eff7d6e610a53c7';
const DIRECTORY = new URL('../downloads/librispeech', import.meta.url).pathname;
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
 * A download - fetched if missing, then checked by its SHA-256
 *
 * @param {string} url - Its URL
 * @param {string} directory - The downloads' directory
 * @param {string} name - Its file's name there
 * @param {string} sha256 - Its SHA-256
 * @returns {Promise<string>} Its path
 */
export async function download(url, directory, name, sha256) {
    const path = `${directory}/${name}`;
    mkdirSync(directory, {'recursive': true});
    if (!existsSync(path)) {
        console.log(`downloading ${url}`);
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`${url}: ${response.status}`);
        }
        await pipeline(Readable.fromWeb(response.body), createWriteStream(`${path}.tmp`));
        renameSync(`${path}.tmp`, path);
    }
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(path)) {
        hash.update(chunk);
    }
    const digest = hash.digest('hex');
    if (digest !== sha256) {
        throw new Error(`${path}: SHA-256 ${digest}, not ${sha256}`);
    }
    return path;
}


/**
 * A LibriSpeech subset's utterances - downloaded, checked, and unpacked as needed
 *
 * @param {string} subset - The subset's name ("test-clean", "dev-clean", or "train-clean-100")
 * @param {string} [directory] - The downloads' directory
 * @param {Object<string, string>} [subsets] - Each subset's archive's SHA-256
 * @returns {Promise<{speaker: string, id: string, flac: string, text: string}[]>} Its utterances, in order
 */
export async function utterances(subset, directory = DIRECTORY, subsets = SUBSETS) {
    const unpacked = `${directory}/LibriSpeech/${subset}`;
    if (!existsSync(unpacked)) {
        const archive = await download(`${MIRROR}/12/${subset}.tar.gz`, directory, `${subset}.tar.gz`, subsets[subset]);
        await run('tar', ['-xzf', archive, '-C', directory], 1800000);
    }
    const out = [];
    for (const speaker of readdirSync(unpacked).sort()) {
        for (const chapter of readdirSync(`${unpacked}/${speaker}`).sort()) {
            const transcript = `${unpacked}/${speaker}/${chapter}/${speaker}-${chapter}.trans.txt`;
            for (const line of readFileSync(transcript, 'utf8').trim().split('\n')) {
                const [id, ...words] = line.split(' ');
                out.push({speaker, id, 'flac': `${unpacked}/${speaker}/${chapter}/${id}.flac`, 'text': words.join(' ').toLowerCase()});
            }
        }
    }
    return out;
}


/**
 * LibriSpeech's language model text: 14,500 public domain books (those LibriSpeech's dev and test sets read left out),
 * normalized - a sentence a line, uppercase, numbers in words - 40 million lines, 803 million words, sorted
 *
 * @param {string} [directory] - The downloads' directory
 * @param {string} [sha256] - Its SHA-256
 * @returns {Promise<string>} The path of its gzipped text, downloaded and checked
 */
export function lmText(directory = DIRECTORY, sha256 = LM_TEXT_SHA256) {
    return download(`${MIRROR}/11/librispeech-lm-norm.txt.gz`, directory, 'librispeech-lm-norm.txt.gz', sha256);
}


/**
 * Convert an utterance's FLAC to a 16 kHz WAV file
 *
 * @param {string} flac - The FLAC file
 * @param {string} path - The WAV file
 * @param {Function} [execute] - Runs afconvert (run)
 * @returns {Promise<void>}
 */
export async function convert(flac, path, execute = run) {
    await execute('afconvert', ['-f', 'WAVE', '-d', 'LEI16@16000', flac, `${path}.tmp.wav`], 60000);
    renameSync(`${path}.tmp.wav`, path);
}
