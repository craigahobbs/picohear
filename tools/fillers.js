// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// The filler sounds - in the word list (tools/words.js), and among a site's expected phrases (voice-commands' compiler
// adds them), so a filler is heard as one, and a site can ignore it (voice-commands' isFiller) instead of hearing a
// command
export const FILLERS = ['hmm', 'mm', 'mhm', 'huh', 'uh', 'um', 'ah', 'oh', 'er'];


// The fillers people say otherwise than PicoVox's front end does, for the word list - "hmm" (HH M) has a vowel when it's
// said aloud, and without it the nearest word is "home"
export const FILLER_PHONES = {'hmm': 'HH AH M'};
