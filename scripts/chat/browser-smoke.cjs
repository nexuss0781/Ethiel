'use strict';
const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');

(async () => {
    const browser = await chromium.launch({executablePath: process.env.CHROME_BIN || undefined, headless: true});
    try {
        const page = await browser.newPage();
        await page.goto('http://127.0.0.1:8080/');
        assert.match(await page.title(), /Ethiel/);
        await page.getByText('SmolLM2 · 360M Instruct').waitFor();
        const input = page.getByRole('textbox', {name: 'Your message'});
        const send = page.getByRole('button', {name: 'Send'});
        const messages = page.getByRole('log');
        const replies = messages.locator('.assistant p');
        const ask = async (prompt, index) => {
            await input.fill(prompt);
            await send.click();
            const reply = replies.nth(index);
            await reply.waitFor({timeout: 30000});
            return reply.innerText();
        };
        await ask('For this chat, my name is Alice. Please say hello.', 0);
        const recall = await ask('What is my name?', 1);
        assert.match(recall, /\bAlice\b/i);
        await ask('Actually, my name is Bob, not Alice.', 2);
        const corrected = await ask('What is my name now?', 3);
        assert.match(corrected, /\bBob\b/i);
        assert.doesNotMatch(corrected, /\bAlice\b/i);
        await page.getByRole('button', {name: 'New chat'}).click();
        assert.equal(await replies.count(), 0);
        console.log('::notice title=Real browser chat::SmolLM2-360M remembered Alice, accepted Bob as the correction, and reset the conversation.');
    } finally {
        await browser.close();
    }
})().catch(err => { console.error(err); process.exitCode = 1; });
