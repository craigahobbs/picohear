// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {WORDS, frames, logged, runTool, tempDir, writeOutputs, writeSite} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {encodeWords} from '../../lib/words.js';
import {main} from '../../tools/wer.js';
import {phraseModel} from '../../lib/decoder.js';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


// The clips: what's said, and what the network hears - all of it, a word more, a word less, and "dog", not a word
const CLIPS = [
    ['a cat', ['AH', '-', 'K', 'AE', 'T']],
    ['cat', ['AH', '-', 'K', 'AE', 'T']],
    ['a cat at', ['AH', '-', 'K', 'AE', 'T', '-']],
    ['a dog', ['AH', '-', 'D', 'AO', 'G']]
].map(([text, phones], ix) => ({'path': `human/${ix}.wav`, text, 'logProbs': frames('-', ...phones)}));


// Write the word file and the outputs - their arguments
function writeFiles(dir) {
    writeFileSync(`${dir}/words.bin`, encodeWords(WORDS));
    writeOutputs(`${dir}/outputs`, CLIPS);
    return [`${dir}/words.bin`, `${dir}/outputs`];
}


test('wer', async (context) => {
    const files = writeFiles(tempDir(context));
    const output = logged(context);

    // The first two clips of four at a limit of two are the first and third - one error of five words
    await main([...files, '--limit=2', '--examples=2']);
    assert.match(output[0], /^WER 20\.0% \(5 words, 0\.0% not in the word list\) options \{\} - \d+ s$/);
    assert.deepEqual(output.slice(1), ['  0/2 ref a cat\n       hyp a cat\n  1/3 ref a cat at\n       hyp a cat']);

    // Each clip - an error in each but the first, "dog" not in the word list
    output.length = 0;
    await main(files);
    assert.equal(output.length, 1);
    assert.match(output[0], /^WER 37\.5% \(8 words, 12\.5% not in the word list\) options \{\} - \d+ s$/);
});


test('wer, the options', async (context) => {
    const files = writeFiles(tempDir(context));
    const output = logged(context);

    // Words so costly that none is heard
    const costly = ['--lm-weight=0.5', '--word-bonus=-1000', '--blank-penalty=0'];
    await main([...files, ...costly, '--examples=1']);
    assert.match(output[0], /^WER 100\.0% \(8 words, 12\.5% not in the word list\) options \{.*\} - \d+ s$/);
    assert.deepEqual(JSON.parse(output[0].match(/\{.*\}/)[0]), {'lmWeight': 0.5, 'wordBonus': -1000, 'blankPenalty': 0});
    assert.deepEqual(output.slice(1), ['  2/2 ref a cat\n       hyp ']);

    // A narrow beam loses hearing nothing - "cat", "cat", "cat", and "a" are heard
    output.length = 0;
    await main([...files, ...costly, '--beam=8']);
    assert.match(output[0], /^WER 50\.0% \(8 words, 12\.5% not in the word list\) options \{"beam":8,/);
});


test('wer, a site\'s phrases', async (context) => {
    const dir = tempDir(context);
    const files = writeFiles(dir);
    const expect = phraseModel([{'text': 'a dog', 'phones': 'AH | D AO G'}]);
    const site = writeSite(`${dir}/site`, {'commands': [], expect, 'bank': {'commands': {}}});
    const output = logged(context);

    // The phrase's words are words, too - "a dog" is heard
    await main([...files, '--site'], site);
    assert.match(output[0], /^WER 25\.0% \(8 words, 0\.0% not in the word list\) options \{\} - \d+ s$/);

    // With no share of the language model, "dog" is still a word
    output.length = 0;
    await main([...files, '--site', '--phrase-weight=0'], site);
    assert.match(output[0], /^WER \d+\.\d% \(8 words, 0\.0% not in the word list\) options \{\} - \d+ s$/);
});


test('wer, the command line', async (context) => {
    const {status, stdout, stderr} = await runTool('wer.js', writeFiles(tempDir(context)));
    assert.deepEqual([status, stderr], [0, '']);
    assert.match(stdout, /^WER 37\.5% \(8 words, 12\.5% not in the word list\) options \{\} - \d+ s\n$/);
});
