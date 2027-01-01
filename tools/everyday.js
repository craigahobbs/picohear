// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// Everyday sentences - what people say today (messages, reminders, questions), for the words and the language model
// (tools/words.js), as the books have none of it ("email", "website", "app"). A local language model writes them: Qwen 4,
// through Ollama (Apache 2.0) - pinned by its checkpoint's digest, as Phonon is (tools/voices/phonon.js).
//
//     node tools/everyday.js <out directory>
//
// Each topic's sentences of each kind are a request, and its answer a file (<out directory>/<topic>-<kind>.txt - one
// that's there isn't asked for again).
//
// And sentences people wrote, all CC0: Tatoeba's (train/data/tatoeba.txt - its English sentences of 2026-12-26, but those
// of its stock names, "Tom" and the like; here, as its export is replaced each week), and those Common Voice's volunteers
// contributed (downloaded).
//
// All of them, as tools/corpus.js's sentences - 3 to 24 words, each once, and none of the test sets' (train/data/'s
// everyday.json and contributed.json) - are <out directory>/sentences.jsonl: {"id", "text", "phones"}.

import {download, label} from './librispeech.js';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import process from 'node:process';


const OLLAMA = 'http://localhost:11434';
const MODEL = 'qwen4:35b-a3b';
const DIGEST = 'a6ea9e374c39';

// Common Voice's contributed sentences (CC0), at a commit
const COMMON_VOICE = 'https://raw.githubusercontent.com/common-voice/common-voice/39ccc5564495b94f09a07d10404e24580b50b0f6/server/data/en';
const COMMON_VOICE_SHA256 = '31ac8e200449ebd7aee4a8c6bd16d4dafd076cf11f7c3efe1035f0283712d136';

// The requests at a time - more are no faster - and between unloading the model: its memory grows, about 1 GB each 6 requests
const JOBS = 4;
const LOADED = 200;

// What the sentences are about, and their kinds
const TOPICS = [
    'cooking dinner', 'groceries and shopping lists', 'ordering food and takeout', 'restaurants and reservations', 'coffee and breakfast',
    'baking and desserts', 'diets and healthy eating', 'parties and birthdays', 'holidays and family gatherings', 'weddings',
    'babies and toddlers', 'kids and school', 'teachers and homework', 'college and exams', 'childcare and babysitters', 'pets and the vet',
    'dating and relationships', 'friends and weekend plans', 'neighbors', 'parents and grandparents', 'moving to a new home',
    'renting an apartment', 'buying a house', 'home repairs and plumbing', 'cleaning and laundry', 'furniture and decorating',
    'gardening and the yard', 'kitchen appliances', 'heating and air conditioning', 'electricity and the power going out',
    'phones and apps', 'laptops and computers', 'passwords and logging in', 'the internet and wifi', 'websites and online accounts',
    'email', 'text messages and group chats', 'social media', 'photos and videos', 'streaming shows and movies', 'music and playlists',
    'podcasts and audiobooks', 'video games', 'video calls', 'software updates and crashes', 'downloads and files', 'printers and scanners',
    'headphones and speakers', 'smart home devices', 'chargers and batteries', 'online shopping and deliveries', 'returns and refunds',
    'clothes and shoes', 'haircuts and beauty', 'gifts', 'sales and discounts', 'banking and credit cards', 'bills and subscriptions',
    'budgets and saving', 'taxes', 'insurance', 'investing and retirement', 'loans and debt', 'job interviews and resumes', 'a new job',
    'meetings', 'deadlines and projects', 'coworkers and bosses', 'presentations and reports', 'spreadsheets and documents',
    'remote work', 'vacation days and schedules', 'sales and customers', 'software development', 'marketing and design',
    'construction and contractors', 'a small business', 'restaurant work and shifts', 'nurses and hospitals', 'doctor appointments',
    'the dentist', 'medicine and the pharmacy', 'colds, headaches, and allergies', 'injuries and physical therapy',
    'mental health and stress',
    'sleep', 'the gym and working out', 'running and cycling', 'yoga and stretching', 'football and basketball', 'baseball and soccer',
    'swimming and the beach', 'hiking and camping', 'skiing and snow', 'fishing and boats', 'road trips', 'flights and airports',
    'hotels and vacation rentals', 'passports and travel plans', 'trains, buses, and the subway', 'driving and traffic',
    'parking', 'car repairs', 'gas and electric cars', 'directions and maps', 'rideshares and taxis', 'the weather',
    'storms and emergencies',
    'the news', 'elections and government', 'the post office and packages', 'libraries and books', 'museums and concerts',
    'television', 'celebrities and gossip', 'art and crafts', 'photography', 'learning a language', 'playing an instrument',
    'science and space', 'history and geography', 'math and measurements', 'time and dates', 'lost and found things', 'being late',
    'running errands', 'morning routines', 'the weekend', 'volunteering and church', 'apologies and thanks', 'small talk', 'feelings',
    'jokes and funny stories', 'advice', 'arguments and disagreements', 'legal problems', 'immigration and visas', 'security and scams',
    'robots and artificial intelligence', 'the environment and recycling', 'farms and animals', 'night life and bars',
    'elevators, offices, and buildings', 'tools and hardware stores', 'toys and games', 'memories and childhood'
];
const KINDS = [
    'text messages to a friend', 'text messages to family', 'messages to coworkers in a work chat', 'sentences from short emails',
    'reminders and notes to themselves', 'questions they ask a search engine or a phone assistant',
    'voice notes about their day', 'requests and complaints to customer service', 'plans and invitations',
    'opinions and small talk', 'instructions and explanations to someone', 'news they tell someone'
];


// Ask the language model - its answer, streamed (a slow one would time out before its first byte). An error (an answer's last
// line, if the model stops in it) is asked again, 4 tries.
async function ask(request) {
    for (let attempt = 1; ; attempt += 1) {
        const response = await fetch(`${OLLAMA}/api/chat`, {
            'method': 'POST',
            'body': JSON.stringify({'model': MODEL, ...request})
        });
        const body = await response.text();
        const lines = response.ok ?
            body.trim().split('\n').map((line) => JSON.parse(line)) : [{'error': `HTTP ${response.status} ${body}`}];
        const {error} = lines.at(-1);
        if (error === undefined) {
            return lines.map(({message}) => message.content).join('');
        }
        if (attempt === 4) {
            throw new Error(`Everyday sentences: ${error}`);
        }
        await new Promise((resolve) => {
            setTimeout(resolve, 5000 * attempt);
        });
    }
}


// A file of train/data/ - its text
const trainData = (name) => readFileSync(new URL(`../train/data/${name}`, import.meta.url), 'utf8');


// The sentences people wrote - Tatoeba's and Common Voice's, a line each
async function peoples() {
    const directory = new URL('../downloads/common-voice', import.meta.url).pathname;
    const name = 'sentence-collector.txt';
    return trainData('tatoeba.txt') + readFileSync(await download(`${COMMON_VOICE}/${name}`, directory, name, COMMON_VOICE_SHA256), 'utf8');
}


// Main - a test gives its own topics and kinds, and people's sentences
export async function main([outDir], topics = TOPICS, kinds = KINDS, peoplesText = peoples) {
    mkdirSync(outDir, {'recursive': true});
    const requests = kinds.flatMap((kind, kindIndex) => topics.map((topic, topicIndex) => ({
        'file': `${outDir}/${topicIndex}-${kindIndex}.txt`,
        'seed': topicIndex * kinds.length + kindIndex,
        'prompt': `Write 60 different sentences people might say out loud today, in American English - ${kind}. The topic is ${topic}. ` +
            'Make them natural and varied, as people really talk: some short, some long (4 to 20 words each), statements, questions, ' +
            'and requests, with everyday words and specific details. One complete sentence per line - no numbering, labels, quotes, ' +
            'emoji, or anything else.'
    })));

    // Ask for the ones not yet written
    const queue = requests.filter(({file}) => !existsSync(file));
    console.log(`${requests.length} requests, ${queue.length} to make`);
    if (queue.length > 0) {
        const {models} = await (await fetch(`${OLLAMA}/api/tags`)).json();
        const digest = models.find((model) => model.name === MODEL)?.digest;
        if (!digest?.startsWith(DIGEST)) {
            const installed = digest?.slice(0, DIGEST.length) ?? 'not installed';
            throw new Error(`Everyday sentences: Ollama's ${MODEL} is ${installed}, not the pinned ${DIGEST}`);
        }
    }
    while (queue.length > 0) {
        const batch = queue.splice(0, LOADED);
        await Promise.all(Array.from({'length': JOBS}, async () => {
            while (batch.length > 0) {
                const {file, seed, prompt} = batch.shift();
                writeFileSync(file, await ask({
                    'think': false,
                    'options': {'temperature': 1, seed, 'num_ctx': 8192, 'num_predict': 2000},
                    'messages': [{'role': 'user', 'content': prompt}]
                }));
            }
        }));
        await ask({'messages': [], 'keep_alive': 0});
    }

    // The sentences
    const letters = (line) => line.toLowerCase().replace(/[^a-z0-9]/g, '');
    const tests = new Set(['everyday.json', 'contributed.json'].flatMap((name) => JSON.parse(trainData(name))).map(letters));
    const seen = new Set();
    const lines = [];
    let words = 0;
    const written = [...requests.map(({file}) => readFileSync(file, 'utf8')), await peoplesText()].join('\n').replaceAll('’', "'");
    for (const line of written.split('\n').filter((sentence) => sentence.trim() !== '' && !tests.has(letters(sentence)))) {
        const {text, phones} = label(line);
        const count = text.split(' ').length;
        if (count >= 3 && count <= 24 && /^[a-z' ]+$/.test(text) && !seen.has(text)) {
            seen.add(text);
            lines.push(JSON.stringify({'id': createHash('sha256').update(text).digest('hex').slice(0, 16), text, phones}));
            words += count;
        }
    }
    writeFileSync(`${outDir}/sentences.jsonl`, `${lines.join('\n')}\n`);
    console.log(`${outDir}/sentences.jsonl: ${lines.length} sentences, ${words} words`);
}


if (import.meta.main) {
    await main(process.argv.slice(2));
}
