// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {existsSync, readFileSync, writeFileSync} from 'node:fs';
import {instantTimers, logged, network, runTool, tempDir, textHash} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {main} from '../../tools/everyday.js';
import test from 'node:test';


const TAGS = 'http://localhost:11434/api/tags';
const CHAT = 'http://localhost:11434/api/chat';
const tags = (digest) => JSON.stringify({'models': [{'name': 'other', 'digest': '1'}, {'name': 'qwen4:35b-a3b', digest}]});
const PINNED = tags('a6ea9e374c39abcd');
const message = (content) => `${JSON.stringify({'message': {content}})}\n`;
const answer = (...lines) => lines.map((line, ix) => message(ix === 0 ? line : `\n${line}`)).join('');

// The sentences' file's texts
const readTexts = (dir) => readFileSync(`${dir}/out/sentences.jsonl`, 'utf8').trimEnd().split('\n').map((line) => JSON.parse(line).text);


test('everyday', async (context) => {
    const dir = tempDir(context);
    const output = logged(context);
    const requests = network(context, {
        [TAGS]: [PINNED],
        [CHAT]: [
            answer('Can you email me the 2 photos?', '', '  Send it now.  ', 'Too short.'),
            answer('send it now', `Too long${' again'.repeat(23)}.`, 'I left my charger at your place.', 'Where are you?'),
            message('')
        ]
    });
    const peoples = () => Promise.resolve(
        'Do you like jazz?\nIt’s closed for renovations.\nsend it now\nThere is nothing wrong with it.\n'
    );
    await main([`${dir}/out`], ['phones'], ['messages', 'questions'], peoples);

    // Each topic's sentences of each kind are asked for, each with its own seed - and the model is unloaded
    assert.deepEqual(requests.map(([url]) => url), [TAGS, CHAT, CHAT, CHAT]);
    const bodies = requests.slice(1).map(([, {body}]) => JSON.parse(body));
    assert.deepEqual(bodies.pop(), {'model': 'qwen4:35b-a3b', 'messages': [], 'keep_alive': 0});
    assert.deepEqual(bodies.map(({model, options: {seed}}) => [model, seed]), [['qwen4:35b-a3b', 0], ['qwen4:35b-a3b', 1]]);
    assert.match(bodies[1].messages[0].content, /in American English - questions\. The topic is phones\./);

    // The sentences as they're said, and people's - not one that's too short or too long, one again, or one of the test sets'
    assert.deepEqual(readTexts(dir), [
        'can you email me the two photos', 'send it now', 'where are you', 'do you like jazz', "it's closed for renovations"
    ]);
    const [first] = readFileSync(`${dir}/out/sentences.jsonl`, 'utf8').split('\n');
    assert.deepEqual(JSON.parse(first), {
        'id': textHash('can you email me the two photos'), 'text': 'can you email me the two photos',
        'phones': 'K AE N | Y UW | IY M EY L | M IY | DH AH | T UW | F OW T OW Z'
    });
    assert.deepEqual(output, ['2 requests, 2 to make', `${dir}/out/sentences.jsonl: 5 sentences, 21 words`]);

    // Made again, nothing is asked for
    output.length = 0;
    await main([`${dir}/out`], ['phones'], ['messages', 'questions'], peoples);
    assert.equal(requests.length, 4);
    assert.equal(output[0], '2 requests, 0 to make');
});


test('everyday, errors', async (context) => {
    const dir = tempDir(context);
    logged(context);
    network(context, {[TAGS]: ['{"models": []}', tags('123456789abcdef'), PINNED], [CHAT]: [500, 500, 500, 500]});
    const delays = instantTimers(context);
    for (const error of [
        "Everyday sentences: Ollama's qwen4:35b-a3b is not installed, not the pinned a6ea9e374c39",
        "Everyday sentences: Ollama's qwen4:35b-a3b is 123456789abc, not the pinned a6ea9e374c39",
        'Everyday sentences: HTTP 500 the error'
    ]) {
        await assert.rejects(main([`${dir}/out`], ['phones'], ['messages']), new Error(error));
    }
    assert.ok(!existsSync(`${dir}/out/0-0.txt`));
    assert.deepEqual(delays, [5000, 10000, 15000]);
});


test('everyday, an answer that stops', async (context) => {
    const dir = tempDir(context);
    logged(context);
    instantTimers(context);
    network(context, {
        [TAGS]: [PINNED],
        [CHAT]: [`${message('Where ar')}{"error": "the model stopped"}\n`, answer('Send it now.'), message('')]
    });
    await main([`${dir}/out`], ['phones'], ['messages'], () => Promise.resolve(''));

    // It's asked again - none of the first answer is kept
    assert.equal(readFileSync(`${dir}/out/0-0.txt`, 'utf8'), 'Send it now.');
});


test('everyday, the command line', async (context) => {
    // Every request's answer is there
    const dir = tempDir(context);
    for (let topic = 0; topic < 200; topic += 1) {
        for (let kind = 0; kind < 12; kind += 1) {
            writeFileSync(`${dir}/${topic}-${kind}.txt`, 'Where are you?\n');
        }
    }
    writeFileSync(`${dir}/collected.txt`, 'The server is written in TypeScript.\n');
    const {status, stdout, stderr} = await runTool('everyday.js', [dir], {'./librispeech.js': `
        export const label = (text) => ({'text': text.toLowerCase().replace(/[^a-z' ]/g, ''), 'phones': ''});
        export const download = async (url, directory, name) => {
            console.log(new URL(url).host, name);
            return '${dir}/collected.txt';
        };
    `});
    assert.deepEqual([status, stderr], [0, '']);
    assert.match(stdout, /^1752 requests, 0 to make\nraw\.githubusercontent\.com sentence-collector\.txt\n/);

    // The answers' one, Tatoeba's, and Common Voice's
    const sentences = readFileSync(`${dir}/sentences.jsonl`, 'utf8').trimEnd().split('\n').map((line) => JSON.parse(line).text);
    assert.equal(sentences[0], 'where are you');
    assert.ok(sentences.length > 30000);
    assert.equal(sentences.at(-1), 'the server is written in typescript');
});
