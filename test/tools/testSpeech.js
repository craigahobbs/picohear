// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {logged, runTool, tempDir, textHash} from '../helpers.js';
import {readWav, wavBytes} from '../../tools/wav.js';
import {FILLERS} from '../../tools/fillers.js';
import {strict as assert} from 'node:assert';
import {label} from '../../tools/librispeech.js';
import {main} from '../../tools/speech.js';
import test from 'node:test';


// The sentences, by their IDs (a file's order isn't it) - one held out (0x0032 is 50)
const ONE = {'id': '0001aaaaaaaaaaaa', 'text': 'one cat sat', 'phones': 'W AH N | K AE T | S AE T'};
const TWO = {'id': '0002aaaaaaaaaaaa', 'text': 'two', 'phones': 'T UW'};
const THREE = {'id': '0003aaaaaaaaaaaa', 'text': 'three cats', 'phones': 'TH R IY | K AE T S'};
const HELD_OUT = {'id': '0032aaaaaaaaaaaa', 'text': 'a dog', 'phones': 'AH | D AO G'};


// Write the sentences - the arguments (the speech, to <dir>/speech)
function writeSentences(dir) {
    writeFileSync(`${dir}/sentences.jsonl`, `${[THREE, HELD_OUT, ONE, TWO].map((sentence) => JSON.stringify(sentence)).join('\n')}\n`);
    return [`${dir}/sentences.jsonl`, `${dir}/speech`];
}


// A voice source - each clip it speaks (in spoken) half a second of its rate
function voiceSource(source) {
    const spoken = [];
    return {
        'heldOut': new Set(),
        ...source,
        spoken,
        speak(clips, progress, outDir) {
            for (const {file, voice, style, rate, speak} of clips) {
                spoken.push({'path': file.replace(`${outDir}/`, ''), voice, style, rate, speak});
                writeFileSync(file, wavBytes(new Float32Array(8000).fill(rate / 4), 16000));
                progress();
            }
            return Promise.resolve();
        }
    };
}


// The manifest's clips
const readClips = (dir) => readFileSync(`${dir}/speech/clips.jsonl`, 'utf8').trimEnd().split('\n').map((line) => JSON.parse(line));


test('speech', async (context) => {
    const dir = tempDir(context);
    const args = writeSentences(dir);
    const output = logged(context);

    // A plain source - a voice of its sentences, and one held out; and one with styles and rates, and its own phones
    const plain = voiceSource({'engine': 'plain', 'voices': ['Ann Lee', 'Bo'], 'heldOut': new Set(['Bo']), 'clips': 2});
    const styled = voiceSource({
        'engine': 'styled', 'voices': ['cy'], 'clips': 1,
        'clip': (rng) => ({'style': 'happy', 'rate': 1 + rng() / 10}),
        'pronounce': (text) => ({'phones': `the phones of ${text}`, 'speak': `<${text}>`})
    });

    // One clip is spoken already
    mkdirSync(`${dir}/speech/plain/Ann-Lee`, {'recursive': true});
    writeFileSync(`${dir}/speech/plain/Ann-Lee/${TWO.id}.wav`, wavBytes(new Float32Array(16000), 16000));
    await main(args, [plain, styled]);

    // Each training clip has the next sentence - and the held-out voice's, the held-out sentence (once)
    assert.deepEqual(plain.spoken, [
        {'path': `plain/Ann-Lee/${ONE.id}.wav`, 'voice': 'Ann Lee', 'style': null, 'rate': 1, 'speak': 'One cat sat.'},
        {'path': `plain/Bo/${HELD_OUT.id}.wav`, 'voice': 'Bo', 'style': null, 'rate': 1, 'speak': 'A dog.'}
    ]);
    const [{rate}] = styled.spoken;
    assert.ok(rate > 1 && rate < 1.1);
    assert.deepEqual(styled.spoken, [
        {'path': `styled/cy-happy/${THREE.id}.wav`, 'voice': 'cy', 'style': 'happy', rate, 'speak': '<three cats>'}
    ]);

    // The manifest
    const clip = (engine, name, {id, text, phones}) => ({'path': `${engine}/${name}/${id}.wav`, id, engine, text, phones});
    assert.deepEqual(readClips(dir), [
        {...clip('plain', 'Ann-Lee', ONE), 'voice': 'Ann Lee', 'style': null, 'split': 'train', 'rate': 1, 'seconds': 0.5},
        {...clip('plain', 'Ann-Lee', TWO), 'voice': 'Ann Lee', 'style': null, 'split': 'train', 'rate': 1, 'seconds': 1},
        {...clip('plain', 'Bo', HELD_OUT), 'voice': 'Bo', 'style': null, 'split': 'val-voice', 'rate': 1, 'seconds': 0.5},
        {
            ...clip('styled', 'cy-happy', THREE), 'phones': 'the phones of three cats', 'voice': 'cy', 'style': 'happy', 'split': 'train',
            'rate': Number(rate.toFixed(3)), 'seconds': 0.5
        }
    ]);
    assert.deepEqual(output, ['4 clips, 3 to speak', `${dir}/speech/clips.jsonl: train 0.0 h, val 0.0 h, val-voice 0.0 h`]);

    // Made again, nothing is spoken, and the clips' rates are the same
    plain.spoken.length = 0;
    const clips = readClips(dir);
    await main(args, [plain, styled]);
    assert.equal(plain.spoken.length, 0);
    assert.deepEqual(readClips(dir), clips);
});


test('speech, the clips a voice', async (context) => {
    const dir = tempDir(context);
    const args = writeSentences(dir);
    const output = logged(context);

    // Every 20th clip is a held-out sentence, and a held-out voice has 100 clips at most (the source has a sentence of its
    // own for each clip, so each is spoken)
    let count = 0;
    const source = voiceSource({
        'engine': 'plain', 'voices': ['Ann', 'Bo'], 'heldOut': new Set(['Bo']), 'clips': 1,
        'clip': () => ({'style': `style${count++}`, 'rate': 1})
    });
    await main([...args, '--plain=400'], [source]);
    const splits = readClips(dir).map(({voice, split, text}) => `${voice} ${split} ${split === 'train' ? '' : text}`);
    const tally = Object.fromEntries(Map.groupBy(splits, (split) => split).entries().map(([split, {length}]) => [split, length]));
    assert.deepEqual(tally, {'Ann train ': 380, 'Ann val a dog': 20, 'Bo val-voice a dog': 100});
    assert.equal(splits.indexOf('Ann val a dog'), 19);

    // The progress, each 500 clips
    assert.equal(output.length, 3);
    assert.match(output[1], /^ {2}500 of 500 \(\d+\.\d min\)$/);
});


test('speech, fragments', async (context) => {
    const dir = tempDir(context);
    const args = writeSentences(dir);
    logged(context);
    const source = voiceSource({'engine': 'plain', 'voices': ['Ann', 'Bo'], 'heldOut': new Set(['Bo']), 'clips': 0});
    await main([...args, '--fragments=20'], [source]);

    // Each is one to four words of a training sentence, with their phones, named by their hash - never the held-out voice's
    const clips = readClips(dir);
    assert.equal(new Set(clips.map(({path}) => path)).size, clips.length);
    for (const {path, id, text, phones, voice, split} of clips) {
        assert.equal(id, textHash(text));
        assert.equal(path, `plain/Ann/f-${id}.wav`);
        assert.equal(voice, 'Ann');
        assert.equal(split, 'train');
        const sentence = [ONE, TWO, THREE].find((other) => other.text.includes(text));
        const start = sentence.text.split(' ').indexOf(text.split(' ')[0]);
        assert.equal(phones, sentence.phones.split(' | ').slice(start, start + text.split(' ').length).join(' | '));
    }
    assert.ok(clips.some(({text}) => text === 'two'));
    assert.ok(clips.some(({text}) => text.includes(' ')));
});


test('speech, the 20th fragment', async (context) => {
    const dir = tempDir(context);
    logged(context);

    // Twenty sentences of a word, each a fragment of its own - the last is for validation
    const sentences = Array.from({'length': 20}, (_unused, ix) => ({'id': `00${10 + ix}aaaaaaaaaaaa`, 'text': `w${ix}`, 'phones': 'AH'}));
    writeFileSync(`${dir}/sentences.jsonl`, `${sentences.map((sentence) => JSON.stringify(sentence)).join('\n')}\n`);
    const source = voiceSource({'engine': 'plain', 'voices': ['Ann'], 'clips': 0});
    await main([`${dir}/sentences.jsonl`, `${dir}/speech`, '--fragments=20'], [source]);
    assert.deepEqual(readClips(dir).map(({text, split}) => [text, split]), [
        ...sentences.slice(0, 19).map(({text}) => [text, 'train']), ['w19', 'val']
    ]);
});


test('speech, fillers', async (context) => {
    const dir = tempDir(context);
    const args = writeSentences(dir);
    logged(context);
    const source = voiceSource({'engine': 'plain', 'voices': ['Ann', 'Bo'], 'heldOut': new Set(['Bo']), 'clips': 0});
    await main([...args, '--fillers=21'], [source]);

    // Each filler alone, then before a fragment (its phones, then the fragment's) - named by the hash of its place and text,
    // and the 20th for validation
    const clips = readClips(dir);
    const fillers = [...FILLERS, 'uh huh'];
    assert.equal(clips.length, 21);
    for (const [ix, {path, id, text, phones, voice, split}] of clips.entries()) {
        const filler = label(fillers[(ix >> 1) % fillers.length]);
        assert.equal(id, textHash(`${ix} ${text}`));
        assert.equal(path, `plain/Ann/h-${id}.wav`);
        assert.equal(voice, 'Ann');
        assert.equal(split, ix === 19 ? 'val' : 'train');
        if (ix % 2 === 0) {
            assert.deepEqual({text, phones}, filler);
        } else {
            assert.ok(text.startsWith(`${filler.text} `));
            assert.ok(phones.startsWith(`${filler.phones} | `));
            const fragment = text.slice(filler.text.length + 1);
            assert.ok([ONE, TWO, THREE].some((sentence) => sentence.text.includes(fragment)), fragment);
            assert.equal(phones.split(' | ').length, text.split(' ').length);
        }
    }
});


test('speech, replies', async (context) => {
    const dir = tempDir(context);
    const args = writeSentences(dir);
    logged(context);
    const source = voiceSource({'engine': 'plain', 'voices': ['Ann', 'Bo'], 'heldOut': new Set(['Bo']), 'clips': 0});
    await main([...args, '--replies=37'], [source]);

    // The replies in turn, the first again after the last - said again, a clip of its own
    const clips = readClips(dir);
    assert.equal(clips.length, 37);
    assert.deepEqual(clips.slice(0, 3).map(({text}) => text), ['yes', 'no', 'yeah']);
    assert.equal(clips[36].text, 'yes');
    assert.notEqual(clips[36].path, clips[0].path);
    assert.equal(new Set(clips.map(({text}) => text)).size, 36);
    for (const [ix, {path, id, text, phones, split}] of clips.entries()) {
        assert.equal(id, textHash(`${ix} ${text}`));
        assert.equal(path, `plain/Ann/r-${id}.wav`);
        assert.equal(phones, label(text).phones);
        assert.equal(split, ix === 19 ? 'val' : 'train');
    }
});


test('speech, everyday sentences', async (context) => {
    const dir = tempDir(context);
    const args = writeSentences(dir);
    writeFileSync(`${dir}/everyday.jsonl`, [
        {'id': textHash('send it now'), 'text': 'send it now', 'phones': 'S EH N D | IH T | N AW'},
        {'id': '0032bbbbbbbbbbbb', 'text': 'held out', 'phones': 'HH EH L D | AW T'},
        {'id': textHash('call me'), 'text': 'call me', 'phones': 'K AO L | M IY'}
    ].map((sentence) => JSON.stringify(sentence)).join('\n'));
    logged(context);

    // Each voice that isn't held out says the next, by their IDs - not the held-out one
    const plain = voiceSource({'engine': 'plain', 'voices': ['Ann', 'Bo', 'Cy'], 'heldOut': new Set(['Bo']), 'clips': 0});
    await main([...args, `${dir}/everyday.jsonl`, '--everyday=1'], [plain]);
    const texts = ['send it now', 'call me'].sort((first, second) => (textHash(first) < textHash(second) ? -1 : 1));
    assert.deepEqual(readClips(dir).map(({path, split, text}) => [path, split, text]), [
        [`plain/Ann/e-${textHash(texts[0])}.wav`, 'train', texts[0]], [`plain/Cy/e-${textHash(texts[1])}.wav`, 'train', texts[1]]
    ]);
});


test('speech, the command line', async (context) => {
    const dir = tempDir(context);

    // The voice sources - each speaks as its engine's name
    const stub = (engine) => `
        import {writeFileSync} from 'node:fs';
        import {wavBytes} from '${new URL('../../tools/wav.js', import.meta.url)}';
        export default {
            'engine': '${engine}', 'voices': ['Ann'], 'heldOut': new Set(), 'clips': 1,
            async speak(clips, progress) {
                for (const clip of clips) {
                    writeFileSync(clip.file, wavBytes(new Float32Array(8000), 16000));
                    progress();
                }
            }
        };
    `;
    const args = writeSentences(dir);
    const result = await runTool('speech.js', args, {
        './voices/phonon.js': stub('phonon'), './voices/picovox.js': stub('picovox'), './voices/kokoro.js': stub('kokoro')
    });
    assert.deepEqual(result, {
        'status': 0,
        'stdout': `3 clips, 3 to speak\n${dir}/speech/clips.jsonl: train 0.0 h, val 0.0 h, val-voice 0.0 h\n`,
        'stderr': ''
    });
    assert.deepEqual(
        readClips(dir).map(({path}) => path), [`phonon/Ann/${ONE.id}.wav`, `picovox/Ann/${TWO.id}.wav`, `kokoro/Ann/${THREE.id}.wav`]
    );
    assert.equal(readWav(`${dir}/speech/kokoro/Ann/${THREE.id}.wav`).length, 8000);
    assert.ok(!existsSync(`${dir}/speech/models`));
});
