// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

/** @module lib/index */

// PicoHear - speech to text in pure JavaScript: the front end (lib/features.js), the network (lib/model.js), the decoder
// (lib/decoder.js) and its words (lib/words.js), and the written form (lib/numbers.js)

import {Decoder} from './decoder.js';
import {Hearer} from './model.js';
import {logMel} from './features.js';
import {parseWords} from './words.js';
import {writtenText} from './numbers.js';

export {BANDS, SAMPLE_RATE, logMel} from './features.js';
export {Decoder, PHONES} from './decoder.js';
export {Hearer, parseSafetensors} from './model.js';
export {encodeWords, parseWords} from './words.js';
export {writtenText} from './numbers.js';


/**
 * Speech to text
 */
export class PicoHear {
    /**
     * @param {Uint8Array} model - The network (train/src/picohear_train/export.py's safetensors file)
     * @param {Uint8Array} words - The words and language model (tools/words.js's word file)
     */
    constructor(model, words) {
        this.hearer = new Hearer(model);
        this.decoder = new Decoder(parseWords(words));
    }


    /**
     * The text of an utterance
     *
     * @param {Float32Array} audio - The utterance's 16 kHz samples, from -1 to 1
     * @param {Object} [options] - The decoder's options (lib/decoder.js's Decoder.decode)
     * @returns {string} The text - lowercase words, numbers as digits
     */
    transcribe(audio, options) {
        const {frames, count} = logMel(audio);
        return writtenText(this.decoder.decode(this.hearer.logProbs(frames, count), options).join(' '));
    }
}
