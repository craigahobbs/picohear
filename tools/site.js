// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// voice-commands' bank site (../voice-commands), for the measurements of commands: its commands, compiled by its
// compiler - their regular expressions, and the site's phrase model (the decoder's expected phrases)

import {readFileSync} from 'node:fs';

export const SITE = new URL('../../voice-commands/', import.meta.url);


/**
 * The bank site's compiled commands
 *
 * @returns {Promise<Object>} voice-commands' build/compileCommands.mjs's compileCommands of its commands.json
 */
export async function siteCommands() {
    const {compileCommands} = await import(new URL('build/compileCommands.mjs', SITE));
    return compileCommands(JSON.parse(readFileSync(new URL('commands.json', SITE), 'utf8')));
}
