// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {WORDS, frames, logged, runTool, tempDir, textHash, writeOutputs, writeSite} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {encodeWords} from '../../lib/words.js';
import {main} from '../../tools/commands.js';
import {phraseModel} from '../../lib/decoder.js';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


// A site: a home page's commands, the pet page's (its command is their parent), and a question's answer - and its dev
// cases ("a cat" is two commands' - on the home page and on the pet page)
const SITE = {
    'commands': [
        {'id': 'pet', 'text': 'a cat'},
        {'id': 'letter', 'text': 'a'},
        {'id': 'count', 'text': '2', 'values': {'n': 2}},
        {'id': 'same', 'text': 'a cat', 'parent': 'pet'},
        {'id': 'yes', 'text': 'at', 'parent': 'pet', 'question': 'sure'},
        {'id': 'dog', 'text': 'dog'}
    ],
    'expect': phraseModel([{'text': 'dog', 'phones': 'D AO G'}]),
    'bank': {
        'commands': {
            'pet': ['a cat'],
            'same': ['a cat'],
            'letter': ['the letter a'],
            'count': [{'phrase': 'two', 'values': {'n': 2}}, {'phrase': 'too', 'values': {'n': 3}}],
            'yes': [{'phrase': 'at', 'context': 'pet', 'question': 'sure'}],
            'dog': ['dog']
        },
        'none': ['a a', {'phrase': 'a', 'context': 'pet'}, {'phrase': 'cat', 'context': null}]
    }
};

// What the network hears of each phrase - "the letter a" is misheard as "two"; and a clip that isn't a dev case
const CLIPS = [
    ['a cat', ['AH', '-', 'K', 'AE', 'T']],
    ['the letter a', ['T', 'UW', '-']],
    ['two', ['T', 'UW', '-']],
    ['too', ['T', 'UW', '-']],
    ['at', ['AE', 'T']],
    ['dog', ['D', 'AO', 'G']],
    ['a a', ['AH', '-']],
    ['a', ['AH', '-']],
    ['cat', ['K', 'AE', 'T']],
    ['not a case', ['K', 'AE', 'T']]
].map(([text, phones]) => ({'path': `commands/Karen/${textHash(text)}.wav`, text, 'logProbs': frames('-', ...phones)}));


// Write the word file, the outputs, and the site - its URL
function writeFiles(dir) {
    writeFileSync(`${dir}/words.bin`, encodeWords(WORDS));
    writeOutputs(`${dir}/outputs`, CLIPS);
    return writeSite(`${dir}/site`, SITE);
}


test('commands', async (context) => {
    const dir = tempDir(context);
    const site = writeFiles(dir);
    const output = logged(context);

    // Of the seven commands - "the letter a" is heard as another command, and the second "2" isn't 3; of the three none
    // cases - "a a" is heard as "a", a home page command
    await main([`${dir}/words.bin`, `${dir}/outputs`], site);
    assert.deepEqual(output, ['7 command cases: correct 71.4%, wrong 28.6%, missed 0.0%; 3 none cases: acted 33.3%']);

    // The plain decoder - "dog" isn't a word, so it's heard as others, no command - and the failures
    output.length = 0;
    await main([`${dir}/words.bin`, `${dir}/outputs`, '--phrase-weight=0', '--failures=9'], site);
    assert.deepEqual(output, [
        '7 command cases: correct 57.1%, wrong 28.6%, missed 14.3%; 3 none cases: acted 33.3%',
        [
            '  wrong  "the letter a" (letter) heard "2" - count',
            '  wrong  "too" (count) heard "2" - count',
            '  missed "dog" (dog) heard "a 2"',
            '  acted  "a a" (none) heard "a" - letter'
        ].join('\n')
    ]);
});


test('commands, the options', async (context) => {
    const dir = tempDir(context);
    const site = writeFiles(dir);
    const output = logged(context);

    // The first failure alone
    await main([`${dir}/words.bin`, `${dir}/outputs`, '--phrase-weight=0.5', '--beam=8', '--failures=1'], site);
    assert.equal(output[1], '  wrong  "the letter a" (letter) heard "2" - count');

    // Words so costly that none is heard - every command is missed, and no none case acts
    output.length = 0;
    await main([
        `${dir}/words.bin`, `${dir}/outputs`, '--lm-weight=1', '--word-bonus=-1000', '--blank-penalty=0', '--failures=1'
    ], site);
    assert.deepEqual(output, [
        '7 command cases: correct 0.0%, wrong 0.0%, missed 100.0%; 3 none cases: acted 0.0%',
        '  missed "a cat" (pet) heard ""'
    ]);
});


test('commands, a bank with no none cases, and no clips', async (context) => {
    const dir = tempDir(context);
    writeFileSync(`${dir}/words.bin`, encodeWords(WORDS));
    writeOutputs(`${dir}/outputs`, []);
    const site = writeSite(`${dir}/site`, {...SITE, 'bank': {'commands': SITE.bank.commands}});
    const output = logged(context);
    await main([`${dir}/words.bin`, `${dir}/outputs`], site);
    assert.deepEqual(output, ['0 command cases: correct 0.0%, wrong 0.0%, missed 0.0%; 0 none cases: acted 0.0%']);
});


test('commands, the command line', async (context) => {
    const dir = tempDir(context);
    const site = writeFiles(dir);
    const result = await runTool('commands.js', [`${dir}/words.bin`, `${dir}/outputs`], {'./site.js': `
        import {siteCommands as compile} from '${new URL('../../tools/site.js', import.meta.url)}';
        export const SITE = new URL('${site}');
        export const siteCommands = compile;
    `});
    assert.deepEqual(result, {
        'status': 0,
        'stdout': '7 command cases: correct 71.4%, wrong 28.6%, missed 0.0%; 3 none cases: acted 33.3%\n',
        'stderr': ''
    });
});
