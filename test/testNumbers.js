// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {numberWords} from 'picovox/lib/lexicon.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';
import {writtenText} from '../lib/numbers.js';


test('writtenText, every number PicoVox says to a million', () => {
    for (let value = 0; value <= 1000000; value += 1) {
        const spoken = `transfer ${numberWords(value).join(' ')} dollars`;
        assert.equal(writtenText(spoken), `transfer ${value} dollars`, spoken);
    }
});


test('writtenText, large numbers', () => {
    for (const value of [1234567, 20000000, 999999999, 1000000001, 7000000000000, 123456789012]) {
        assert.equal(writtenText(numberWords(value).join(' ')), String(value));
    }
});


test('writtenText, sentences', () => {
    const cases = [
        ['transfer one hundred dollars to mom', 'transfer 100 dollars to mom'],
        ['bet fifty', 'bet 50'],
        ['volume up ten', 'volume up 10'],
        ['which one is it', 'which one is it'],
        ['no one came', 'no one came'],
        ['one dollar', '1 dollar'],
        ['one point five percent', '1.5 percent'],
        ['two point zero five', '2.05'],
        ['a hundred dollars', '100 dollars'],
        ['a thousand and one nights', '1001 nights'],
        ['one hundred and five', '105'],
        ['fifteen hundred', '1500'],
        ['twenty five hundred dollars', '2500 dollars'],
        ['one two three', '1 2 3'],
        ['three two one', '3 2 1'],
        ['the one i want', 'the one i want'],
        ['call five five five one two one two', 'call 5 5 5 1 2 1 2'],
        ['zero', '0'],
        ['a cat and a dog', 'a cat and a dog'],
        ['one hundred and', '100 and'],
        ['the point is', 'the point is'],
        ['two point', '2 point'],
        ['hundred', 'hundred'],
        ['thousand', 'thousand'],
        ['twenty twenty', '20 20'],
        ['five hundred hundred', '500 hundred'],
        ['one thousand thousand', '1000 thousand'],
        ['', '']
    ];
    for (const [spoken, written] of cases) {
        assert.equal(writtenText(spoken), written, spoken);
    }
});
