// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {existsSync, readFileSync, writeFileSync} from 'node:fs';
import {logged, network, runTool, tempDir, textHash} from '../helpers.js';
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
    await main([`${dir}/out`], ['phones'], ['messages', 'questions']);

    // Each topic's sentences of each kind are asked for, each with its own seed - and the model is unloaded
    assert.deepEqual(requests.map(([url]) => url), [TAGS, CHAT, CHAT, CHAT]);
    const bodies = requests.slice(1).map(([, {body}]) => JSON.parse(body));
    assert.deepEqual(bodies.pop(), {'model': 'qwen4:35b-a3b', 'messages': [], 'keep_alive': 0});
    assert.deepEqual(bodies.map(({model, options: {seed}}) => [model, seed]), [['qwen4:35b-a3b', 0], ['qwen4:35b-a3b', 1]]);
    assert.match(bodies[1].messages[0].content, /in American English - questions\. The topic is phones\./);

    // The sentences as they're said - not one that's too short or too long, one again, or one of the test sets'
    assert.deepEqual(readTexts(dir), ['can you email me the two photos', 'send it now', 'where are you']);
    const [first] = readFileSync(`${dir}/out/sentences.jsonl`, 'utf8').split('\n');
    assert.deepEqual(JSON.parse(first), {
        'id': textHash('can you email me the two photos'), 'text': 'can you email me the two photos',
        'phones': 'K AE N | Y UW | IY M EY L | M IY | DH AH | T UW | F OW T OW Z'
    });
    assert.deepEqual(output, ['2 requests, 2 to make', `${dir}/out/sentences.jsonl: 3 sentences, 13 words`]);

    // Made again, nothing is asked for
    output.length = 0;
    await main([`${dir}/out`], ['phones'], ['messages', 'questions']);
    assert.equal(requests.length, 4);
    assert.equal(output[0], '2 requests, 0 to make');
});


test('everyday, errors', async (context) => {
    const dir = tempDir(context);
    logged(context);
    network(context, {[TAGS]: ['{"models": []}', tags('123456789abcdef'), PINNED], [CHAT]: [500]});
    for (const error of [
        "Everyday sentences: Ollama's qwen4:35b-a3b is not installed, not the pinned a6ea9e374c39",
        "Everyday sentences: Ollama's qwen4:35b-a3b is 123456789abc, not the pinned a6ea9e374c39",
        'Everyday sentences: HTTP 500 the error'
    ]) {
        await assert.rejects(main([`${dir}/out`], ['phones'], ['messages']), new Error(error));
    }
    assert.ok(!existsSync(`${dir}/out/0-0.txt`));
});


test('everyday, the command line', async (context) => {
    // Every request's answer is there
    const dir = tempDir(context);
    for (let topic = 0; topic < 200; topic += 1) {
        for (let kind = 0; kind < 12; kind += 1) {
            writeFileSync(`${dir}/${topic}-${kind}.txt`, 'Where are you?\n');
        }
    }
    const {status, stdout, stderr} = await runTool('everyday.js', [dir]);
    assert.deepEqual([status, stderr], [0, '']);
    assert.match(stdout, /^1752 requests, 0 to make\n.*\/sentences\.jsonl: 1 sentences, 3 words\n$/);
});
