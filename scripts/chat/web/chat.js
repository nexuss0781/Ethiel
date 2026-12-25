'use strict';
const ui = Object.fromEntries(['model', 'messages', 'welcome', 'notice', 'input', 'send', 'reset']
    .map(id => [id, document.getElementById(id)]));
let history = [];
let model;
let pending;

function paint(turns) {
    ui.messages.replaceChildren();
    ui.welcome.hidden = turns.length > 0;
    for (const {role, content} of turns) {
        const message = document.createElement('article');
        message.className = `message ${role}`;
        const label = document.createElement('strong');
        label.textContent = role === 'assistant' ? 'Ethiel' : 'You';
        const text = document.createElement('p');
        text.textContent = content; // User and model strings are not HTML.
        message.append(label, text);
        ui.messages.append(message);
    }
    ui.messages.scrollTop = ui.messages.scrollHeight;
}

async function start() {
    try {
        const response = await fetch('./v1/models');
        if (!response.ok) throw new Error('Model discovery failed');
        const {data} = await response.json();
        const id = data?.[0]?.id;
        if (!/^ethiel-smollm2-(135m|360m|1\.7b)$/.test(id)) throw new Error('Unexpected model');
        model = id;
        ui.model.textContent = `SmolLM2 · ${id.split('-').at(-1).toUpperCase()} Instruct`;
        ui.send.disabled = false;
    } catch {
        ui.model.textContent = 'Local model unavailable';
        ui.notice.textContent = 'Start Ethiel’s local CPU server and reload this page.';
    }
}

ui.reset.addEventListener('click', () => {
    pending?.abort();
    pending = undefined;
    history = [];
    ui.input.value = '';
    ui.notice.textContent = '';
    ui.send.disabled = !model;
    paint(history);
    ui.input.focus();
});

for (const button of document.querySelectorAll('[data-prompt]')) {
    button.addEventListener('click', () => { ui.input.value = button.dataset.prompt; ui.input.focus(); });
}

document.querySelector('form').addEventListener('submit', async event => {
    event.preventDefault();
    const text = ui.input.value.trim();
    if (!text || !model || pending) return;
    if (history.length >= 24) {
        ui.notice.textContent = 'This chat is long for the small model. Start a new chat to continue.';
        return;
    }
    const turns = [...history, {role: 'user', content: text}];
    const controller = new AbortController();
    pending = controller;
    ui.send.disabled = true;
    ui.input.value = '';
    ui.notice.textContent = 'Generating on your CPU…';
    paint(turns);
    const timeout = setTimeout(() => controller.abort(), 120000);
    try {
        const response = await fetch('./v1/chat/completions', {
            method: 'POST', headers: {'Content-Type': 'application/json'}, signal: controller.signal,
            body: JSON.stringify({model, messages: turns, temperature: 0, max_tokens: 192, stream: false})
        });
        if (!response.ok) throw new Error('Generation failed');
        const {choices} = await response.json();
        const choice = choices?.[0];
        const answer = choice?.message?.content;
        if (typeof answer !== 'string' || !answer.trim()) throw new Error('No assistant reply');
        if (pending !== controller) return;
        history = [...turns, {role: 'assistant', content: answer}];
        paint(history);
        ui.notice.textContent = choice.finish_reason === 'length' ? 'Reply reached the generation limit.' : '';
    } catch {
        if (pending !== controller) return;
        paint(history);
        if (!ui.input.value) ui.input.value = text;
        ui.notice.textContent = 'No reply received. Retry, shorten the message, or start a new chat.';
    } finally {
        clearTimeout(timeout);
        if (pending === controller) { pending = undefined; ui.send.disabled = false; }
    }
});
void start();
