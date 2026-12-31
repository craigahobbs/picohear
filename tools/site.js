// Licensed under the MIT License
// https://github.com/craigahobbs/picohear/blob/main/LICENSE

// voice-commands' bank site (../voice-commands), for the measurements of commands: its commands, compiled by its
// compiler - their regular expressions, and the site's phrase model (the decoder's expected phrases)

import {readFileSync} from 'node:fs';

export const SITE = new URL('../../voice-commands/', import.meta.url);


/**
 * The bank site's compiled commands
 *
 * @param {URL} [site] - voice-commands' directory URL
 * @returns {Promise<Object>} voice-commands' compiler's compileCommands of its demo's commands.json
 */
export async function siteCommands(site = SITE) {
    const {compileCommands} = await import(new URL('tools/compileCommands.js', site));
    return compileCommands(JSON.parse(readFileSync(new URL('demo/commands.json', site), 'utf8')));
}
