#!/usr/bin/env python3
"""Real CPU inference acceptance smoke; no mocks, regexes used only to score."""
import argparse
import json
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    parser.add_argument('--variant', choices=('135m', '360m', '1.7b'), default='135m')
    parser.add_argument('--observe', action='store_true', help='Report quality misses without failing the transport smoke')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    url = args.url.rstrip('/')

    def request(path, body=None, timeout=60):
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url + path, data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
            return json.load(r)

    deadline = time.monotonic() + 90
    while True:
        try:
            if request('/health', timeout=3).get('status') == 'ok':
                break
        except (OSError, URLError):
            pass
        if time.monotonic() > deadline:
            raise RuntimeError('Native CPU server never became ready')
        time.sleep(1)
    model = 'ethiel-smollm2-' + args.variant
    if model not in {item['id'] for item in request('/v1/models')['data']}:
        raise RuntimeError('Unexpected model alias')
    report = {'model': model, 'greedy': True, 'cases': []}

    def save():
        args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    def ask(name, prompt, pattern, history=None, limit=96):
        turns = [*(history or []), {'role': 'user', 'content': prompt}]
        start = time.monotonic()
        result = request('/v1/chat/completions', {'model': model, 'messages': turns, 'stream': False,
                                                'temperature': 0, 'seed': 42, 'max_tokens': limit})
        choice, = result['choices']
        content = choice['message']['content']
        if choice['message']['role'] != 'assistant' or not isinstance(content, str) or not content.strip():
            raise RuntimeError(f'{name}: invalid assistant response')
        clean = re.search(r'<\|im_(?:start|end)\|>', content) is None
        entry = {'id': name, 'prompt': prompt, 'answer': content, 'stop': choice['finish_reason'],
                 'clean': clean, 'pass': clean and bool(re.search(pattern, content, re.IGNORECASE)),
                 'seconds': round(time.monotonic() - start, 3)}
        report['cases'].append(entry)
        save()
        return entry, [*turns, choice['message']]

    for name, prompt, pattern in (
        ('greeting', 'Hello! What can you help me with?', r'\b(help|assist|answer|questions)\b'),
        ('explain', 'What is gravity? Explain it in one simple sentence.', r'\b(force|attract\w*|pull\w*)\b'),
        ('write', 'Write a short, friendly thank-you note to a friend who helped me move.', r'\b(thank\w*|grateful|appreciate)\b'),
    ):
        ask(name, prompt, pattern, limit=112)

    pairs = [
        ('color', 'The scarf is {value}. What color is the scarf? Answer with one color.', ('red', 'blue')),
        ('fruit', 'The picnic basket contains a {value}. What fruit is in the basket?', ('pear', 'peach')),
    ]
    results = []
    for name, prompt, values in pairs:
        scores = []
        for i, value in enumerate(values):
            other = values[1 - i]
            result, _ = ask(f'{name}-{i}', prompt.format(value=value),
                            rf'(?s)^(?!.*\b{other}\b).*\b{value}\b', limit=48)
            scores.append(result['pass'] and result['stop'] == 'stop')
        results.append(all(scores))

    _, chat = ask('name-intro', 'For this chat, my name is Alice. Please say hello.', r'\bAlice\b', limit=48)
    recall, chat = ask('name-recall', 'What is my name?', r'(?s)^(?!.*\bBob\b).*\bAlice\b', chat, limit=48)
    _, chat = ask('name-correction', 'Actually, my name is Bob, not Alice.', r'\bBob\b', chat, limit=48)
    correction, _ = ask('name-updated', 'What is my name now?', r'(?s)^(?!.*\bAlice\b).*\bBob\b', chat, limit=48)
    english = sum(c['pass'] and c['stop'] == 'stop' for c in report['cases'][:3])
    report['summary'] = {'english': english, 'complete_grounded_pairs': sum(results),
                         'name_recall': recall['pass'] and recall['stop'] == 'stop',
                         'name_correction': correction['pass'] and correction['stop'] == 'stop',
                         'clean_replies': sum(c['clean'] for c in report['cases']),
                         'stopped': sum(c['stop'] == 'stop' for c in report['cases']), 'total': len(report['cases'])}
    report['summary']['basic_chat_pass'] = english == 3 and report['summary']['clean_replies'] == len(report['cases'])
    report['summary']['conversation_pass'] = (report['summary']['basic_chat_pass'] and sum(results) == 2 and
                                              report['summary']['name_recall'] and report['summary']['name_correction'])
    save()
    payload = json.dumps(report['summary']).replace('%', '%25')
    print(f'::notice title=SmolLM2 {args.variant} real CPU chat::{payload}')
    for name in ('greeting', 'explain', 'write', 'name-recall', 'name-updated'):
        case = next(c for c in report['cases'] if c['id'] == name)
        result = json.dumps(case).replace('%', '%25')
        print(f'::notice title=Generated English response::{result}')
    return 0 if args.observe or report['summary']['conversation_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
