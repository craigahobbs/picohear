// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {convert, label, lmText, run, utterances} from '../../tools/librispeech.js';
import {existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync} from 'node:fs';
import {logged, network, tempDir} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {createHash} from 'node:crypto';
import process from 'node:process';
import test from 'node:test';


const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const ARCHIVE_URL = 'https://openslr.elda.org/resources/12/test-clean.tar.gz';
const TEXT_URL = 'https://openslr.elda.org/resources/11/librispeech-lm-norm.txt.gz';


test('label', () => {
    assert.deepEqual(label('The Cat sat, at 2.'), {'text': 'the cat sat at two', 'phones': 'DH AH | K AE T | S AE T | AE T | T UW'});
});


test('run', async (context) => {
    const path = `${tempDir(context)}/out.txt`;
    const script = 'require("node:fs").writeFileSync(process.argv[1], process.argv[2]);';
    assert.equal(await run(process.execPath, ['-e', script, path, 'written'], 60000), undefined);
    assert.equal(readFileSync(path, 'utf8'), 'written');

    // A command that fails, and one that takes too long
    await assert.rejects(run(process.execPath, ['-e', 'process.exit(3)'], 60000), {'code': 3});
    await assert.rejects(run(process.execPath, ['-e', 'setTimeout(() => null, 60000)'], 1), {'killed': true});
});


test('utterances', async (context) => {
    // The subset's archive - two speakers, one with two chapters
    const dir = tempDir(context);
    const files = {
        '61/70968/61-70968.trans.txt': '61-70968-0000 HE BEGAN\n61-70968-0001 A CAT\n',
        '237/134500/237-134500.trans.txt': '237-134500-0000 FRANK READ\n',
        '237/126133/237-126133.trans.txt': '237-126133-0000 HERE SHE WOULD STAY\n'
    };
    for (const [path, text] of Object.entries(files)) {
        const file = `${dir}/source/LibriSpeech/test-clean/${path}`;
        mkdirSync(file.slice(0, file.lastIndexOf('/')), {'recursive': true});
        writeFileSync(file, text);
    }
    await run('tar', ['-czf', `${dir}/archive.tar.gz`, '-C', `${dir}/source`, 'LibriSpeech'], 60000);
    const archive = readFileSync(`${dir}/archive.tar.gz`);
    const output = logged(context);
    const requests = network(context, {[ARCHIVE_URL]: [archive]});

    // Downloaded and unpacked - its utterances, by speaker and chapter
    const downloads = `${dir}/downloads`;
    const unpacked = `${downloads}/LibriSpeech/test-clean`;
    const expected = [
        {'speaker': '237', 'id': '237-126133-0000', 'flac': `${unpacked}/237/126133/237-126133-0000.flac`, 'text': 'here she would stay'},
        {'speaker': '237', 'id': '237-134500-0000', 'flac': `${unpacked}/237/134500/237-134500-0000.flac`, 'text': 'frank read'},
        {'speaker': '61', 'id': '61-70968-0000', 'flac': `${unpacked}/61/70968/61-70968-0000.flac`, 'text': 'he began'},
        {'speaker': '61', 'id': '61-70968-0001', 'flac': `${unpacked}/61/70968/61-70968-0001.flac`, 'text': 'a cat'}
    ];
    const subsets = {'test-clean': sha256(archive)};
    assert.deepEqual(await utterances('test-clean', downloads, subsets), expected);
    assert.deepEqual(output, [`downloading ${ARCHIVE_URL}`]);
    assert.deepEqual(readdirSync(downloads).sort(), ['LibriSpeech', 'test-clean.tar.gz']);

    // Downloaded once
    assert.deepEqual(await utterances('test-clean', downloads, subsets), expected);
    assert.equal(requests.length, 1);
});


test('utterances, a download that isn\'t the pinned one', async (context) => {
    const downloads = `${tempDir(context)}/downloads`;
    logged(context);
    const requests = network(context, {[ARCHIVE_URL]: [404, 'another archive']});
    await assert.rejects(utterances('test-clean', downloads), {'message': `${ARCHIVE_URL}: 404`});
    assert.deepEqual(readdirSync(downloads), []);

    // It isn't unpacked - then, or when it's found again
    const error = {'message': `${downloads}/test-clean.tar.gz: SHA-256 ${sha256('another archive')}, ` +
        'not 39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23'};
    await assert.rejects(utterances('test-clean', downloads), error);
    await assert.rejects(utterances('test-clean', downloads), error);
    assert.equal(requests.length, 2);
    assert.ok(!existsSync(`${downloads}/LibriSpeech`));
});


test('lmText', async (context) => {
    const downloads = `${tempDir(context)}/downloads`;
    const output = logged(context);
    network(context, {[TEXT_URL]: ['the text']});
    const path = await lmText(downloads, sha256('the text'));
    assert.equal(path, `${downloads}/librispeech-lm-norm.txt.gz`);
    assert.equal(readFileSync(path, 'utf8'), 'the text');
    assert.deepEqual(output, [`downloading ${TEXT_URL}`]);

    // The pinned text's SHA-256, by default
    await assert.rejects(lmText(downloads), {'message': `${path}: SHA-256 ${sha256('the text')}, ` +
        'not 927d47656638c2ca93566640e56bcbeb2aa4ca237b8490fe1eff7d6e610a53c7'});
});


test('convert', async (context) => {
    const dir = tempDir(context);
    const commands = [];
    await convert('/speech/61-0.flac', `${dir}/61-0.wav`, (command, args, timeout) => {
        commands.push([command, args, timeout]);
        writeFileSync(args.at(-1), 'the audio');
    });
    assert.deepEqual(commands, [
        ['afconvert', ['-f', 'WAVE', '-d', 'LEI16@16000', '/speech/61-0.flac', `${dir}/61-0.wav.tmp.wav`], 60000]
    ]);
    assert.deepEqual(readdirSync(dir), ['61-0.wav']);
    assert.equal(readFileSync(`${dir}/61-0.wav`, 'utf8'), 'the audio');

    // An error leaves no WAV file
    await assert.rejects(convert('/speech/61-1.flac', `${dir}/61-1.wav`, () => Promise.reject(new Error('afconvert failed'))), {
        'message': 'afconvert failed'
    });
    assert.deepEqual(readdirSync(dir), ['61-0.wav']);
});
