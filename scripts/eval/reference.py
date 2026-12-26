#!/usr/bin/env python3
"""CPU reference cells; no native training or access to the sealed test."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys
from urllib.request import urlopen, Request

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / 'configs/smollm2-shaped-english-eval.json').read_text())
PROTOCOL = CONFIG['protocol']
SYSTEM = 'You are a helpful assistant.'
GEN = PROTOCOL['generation_caps']


def demonstrations(task, config, split, count, shots, exclude=None):
    ids = sorted(range(count), key=lambda i: hashlib.sha256(
        f"{PROTOCOL['id']}|{task}|{config}|{split}|{i}".encode('ascii')).digest())
    selected = [i for i in ids if i != exclude][:shots]
    if len(selected) != shots:
        raise ValueError('not enough demonstration rows')
    return selected


def rating(text):
    result = json.loads(text)
    if not isinstance(result, dict) or set(result) != {'rating'} or type(result['rating']) is not int or not 1 <= result['rating'] <= 10:
        raise ValueError('judge did not emit exactly one integer rating in 1–10')
    return result['rating']


class Model:
    def __init__(self, pin):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        torch.set_num_threads(int(os.environ.get('EVAL_THREADS', '4')))
        self.tokenizer = AutoTokenizer.from_pretrained(pin['repo'], revision=pin['revision'])
        self.model = AutoModelForCausalLM.from_pretrained(
            pin['repo'], revision=pin['revision'], torch_dtype=torch.float32,
            attn_implementation='sdpa').eval()
        self.chat = pin['suite'] == 'instruction'
        self.eos = self.model.generation_config.eos_token_id
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            raise ValueError('model tokenizer has neither a pad token nor an EOS token')

    def render(self, text):
        if not self.chat:
            return text
        messages = text if isinstance(text, list) else [{'role': 'user', 'content': text}]
        return self.tokenizer.apply_chat_template([{'role':'system', 'content':SYSTEM}, *messages],
                                                  tokenize=False, add_generation_prompt=True)

    def predict(self, batch, cap, stops):
        by_budget = {}
        for i, text in enumerate(batch):
            length = len(self.tokenizer.encode(text, add_special_tokens=False))
            budget = min(cap, PROTOCOL['context_tokens'] - length)
            if budget < 1:
                raise ValueError('prompt does not fit context')
            by_budget.setdefault(budget, []).append((i, text))
        self.tokenizer.padding_side = 'left'
        results = [None] * len(batch)
        criteria = question_criteria(self.tokenizer, tuple(stops)) if stops else None
        for budget, indexed in by_budget.items():
            encoded = self.tokenizer([text for _, text in indexed], return_tensors='pt',
                                     add_special_tokens=False, padding=True)
            length = encoded.input_ids.shape[1]
            with self.torch.inference_mode():
                generated = self.model.generate(**encoded, max_new_tokens=budget, do_sample=False,
                                                pad_token_id=self.pad, eos_token_id=self.eos,
                                                stopping_criteria=criteria)
            outputs = self.tokenizer.batch_decode(generated[:, length:], skip_special_tokens=True)
            for (i, _), text in zip(indexed, outputs):
                for stop in stops:
                    text = text.split(stop, 1)[0]
                results[i] = text
        yield from results

    def score(self, items):
        """Batch choices; move trailing prompt whitespace into the continuation for BPE."""
        torch = self.torch
        tokens = []
        for query, choice in items:
            context = query.rstrip()
            cont = query[len(context):] + choice
            full = self.tokenizer.encode(context + cont, add_special_tokens=False)
            prefix = self.tokenizer.encode(context, add_special_tokens=False)
            # If a token straddles the boundary it includes continuation bytes.
            offset = next((i for i, (a, b) in enumerate(zip(full, prefix)) if a != b), len(prefix))
            if not offset or offset >= len(full) or len(full) > PROTOCOL['context_tokens']:
                raise ValueError('invalid scoring boundary or context overflow')
            tokens.append((full, offset))
        width = max(len(ids) for ids, _ in tokens)
        inputs = torch.tensor([ids + [self.pad] * (width-len(ids)) for ids, _ in tokens])
        with torch.inference_mode():
            logits = self.model(inputs).logits
            for i, ((ids, offset), (_, choice)) in enumerate(zip(tokens, items)):
                sl = logits[i, offset-1:len(ids)-1]
                targets = inputs[i, offset:len(ids)]
                logprobs = sl.gather(1, targets[:,None]).squeeze(1) - sl.logsumexp(dim=1)
                yield logprobs.sum().item() / len(choice.removeprefix(' '))


@lru_cache(None)
def question_criteria(tokenizer, stops):
    from transformers import StopStringCriteria, StoppingCriteriaList
    return StoppingCriteriaList([StopStringCriteria(tokenizer, list(stops))])


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i+size]


def rows_for(task, conf, spec, split):
    from datasets import load_dataset
    if 'parquet' in spec:
        from huggingface_hub import hf_hub_download
        source = spec['parquet']
        path = Path(hf_hub_download(spec['repo'], source['path'], revision=spec['revision'], repo_type='dataset'))
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != source['sha256']:
                raise ValueError('dataset parquet hash mismatch')
        return load_dataset('parquet', data_files={split: str(path)}, split=split)
    return load_dataset(spec['repo'], conf, revision=spec['revision'], split=split, trust_remote_code=True)


def public_cell(model, task, spec, limit, single_config=None, row_window=None):
    from smollm2.tasks import TASKS_TABLE
    from lighteval.tasks.extended.ifeval.main import ifeval_metric, ifeval_prompt
    from lighteval.metrics.normalizations import gsm8k_normalizer, harness_triviaqa_normalizer
    config_names = {'mmlu_cloze':'mmlu', 'commonsenseqa':'commonsense_qa', 'triviaqa':'trivia_qa',
                    'openbookqa':'openbook_qa', 'mmlu_pro_diagnostic':'mmlu_pro'}
    report = {}
    details = {}
    for conf in spec['configs']:
        if single_config and conf != single_config:
            continue
        print(f'{task}/{conf}', flush=True)
        name = {'arc': 'arc:' + conf.split('-')[-1].lower(), 'bbh':'bbh:' + conf}.get(
            task, config_names.get(task, task))
        prompt = ifeval_prompt if task == 'ifeval' else next(t.prompt_function for t in TASKS_TABLE if t.name == name)
        dataset = rows_for(task, conf, spec, spec['split'])
        ds = spec.get('demonstration_split', spec['split'])
        pool = dataset if ds == spec['split'] else rows_for(task, conf, spec, ds)
        results = []
        demo_ids = {}
        n = min(len(dataset), limit) if limit else len(dataset)
        if not n:
            raise ValueError('empty dataset')
        start, end = row_window(conf, n) if row_window else (0, n)
        if not 0 <= start < end <= n:
            raise ValueError('invalid evaluation row window')
        for group in batches(range(start, end), 12 if task in GEN else 8):
            docs = [prompt(dict(dataset[i])) for i in group]
            queries = []
            for i, d in zip(group, docs):
                prefix = ''
                if spec['shots']:
                    ids = demonstrations(task, conf, ds, len(pool), spec['shots'], i if ds == spec['split'] else None)
                    demo_ids[i] = ids
                    for j in ids:
                        demo = prompt(dict(pool[j]))
                        prefix += demo.query + str(demo.choices[demo.gold_index]) + '\n\n'
                queries.append(model.render(prefix + d.query))
            if task not in GEN:
                values = iter(model.score([(q,c) for q,d in zip(queries,docs) for c in d.choices]))
                for d in docs:
                    if d.gold_index < 0:
                        raise ValueError('unlabeled answer in scored split')
                    scores = [next(values) for _ in d.choices]
                    results.append(int(max(range(len(scores)), key=scores.__getitem__) == d.gold_index))
                continue
            stop = [] if task == 'ifeval' else PROTOCOL['question_stops']
            for d, answer in zip(docs, model.predict(queries, GEN[task], stop)):
                if task == 'ifeval':
                    results.append(ifeval_metric([answer], d))
                elif task == 'triviaqa':
                    results.append(int(harness_triviaqa_normalizer(answer.strip()) in d.choices[0]))
                elif task == 'gsm8k':
                    gold = gsm8k_normalizer(d.choices[0])
                    if gold == '[invalid]':
                        raise ValueError('invalid GSM8K gold')
                    results.append(int(gsm8k_normalizer(answer) == gold))
                else:
                    results.append(int(answer.strip() == d.choices[0].strip()))
        n = len(results)
        if task == 'ifeval':
            metrics = {k:100*mean(v for r in results for v in (r[k] if isinstance(r[k],list) else [r[k]]))
                       for k in results[0]}
            report[conf] = {'n':n, **metrics, 'strict_average':mean(metrics[k] for k in
                            ('prompt_level_strict_acc','inst_level_strict_acc'))}
        else:
            report[conf] = {'n':n, 'score':100*mean(results)}
        details[conf] = {'outcomes':results, 'demonstration_ids':demo_ids}
    if not report:
        raise ValueError('no matching benchmark configuration')
    summary = mean(r['score'] for r in report.values()) if task != 'ifeval' else next(iter(report.values()))['strict_average']
    return {'score':summary, 'configs':report, 'details':details}


def github_jsonl(spec, path):
    url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['revision']}/{spec[path]}"
    with urlopen(url, timeout=45) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def mt_cell(model, spec, limit):
    questions = github_jsonl(spec, 'questions')
    if len(questions) != 80:
        raise ValueError('MT-Bench question count changed')
    prompts = {p['name']:p for p in github_jsonl(spec, 'judge_prompts')}
    refs = {r['question_id']:r['choices'][0]['turns'] for r in github_jsonl(spec, 'reference_answers')}
    results = []
    judge_url = 'http://127.0.0.1:8180/v1/chat/completions'
    for q in questions[:limit]:
        qid = q['question_id']
        history, replies = [], []
        for i, turn in enumerate(q['turns']):
            history.append({'role':'user','content':turn})
            reply = next(model.predict([model.render(history)], GEN['mt_bench'], []))
            history.append({'role':'assistant','content':reply})
            replies.append(reply)
            preset = 'single-math-v1' if q['category'] in ('math','reasoning','coding','arena-hard-200') else 'single-v1'
            if i:
                preset = 'single-math-v1-multi-turn' if preset == 'single-math-v1' else 'single-v1-multi-turn'
            p = prompts[preset]
            values = {'question':turn, 'answer':reply, 'question_1':q['turns'][0], 'answer_1':replies[0],
                      'question_2':turn, 'answer_2':reply}
            if 'math' in preset:
                values.update(ref_answer=refs[qid][i], ref_answer_1=refs[qid][0], ref_answer_2=refs[qid][i])
            schema = {'type':'object', 'properties':{'rating':{'type':'integer','enum':list(range(1,11))}},
                      'required':['rating'], 'additionalProperties':False}
            body = {'model':'ethiel-eval-judge', 'temperature':0, 'seed':42, 'max_tokens':spec['judge']['max_new_tokens'],
                    'response_format':{'type':'json_schema','json_schema':{'name':'judge_rating','strict':True,'schema':schema}},
                    'messages':[{'role':'system','content':p['system_prompt']},
                                {'role':'user','content':p['prompt_template'].format(**values) +
                                 '\nOutput only a JSON object with a single integer rating from 1 to 10, e.g. {"rating": 7}. No explanation.'}]}
            with urlopen(Request(judge_url, json.dumps(body).encode(), {'Content-Type':'application/json'}), timeout=300) as stream:
                output = json.load(stream)['choices'][0]['message']['content']
            results.append({'question_id':qid,'turn':i+1,'rating':rating(output)})
    return {'score':mean(r['rating'] for r in results), 'n':len(results), 'details':results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, choices=CONFIG['references'])
    parser.add_argument('--task', required=True, choices=CONFIG['tasks'])
    parser.add_argument('--recipe-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='smoke only; never a baseline')
    parser.add_argument('--config')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('limit must be positive')
    spec = CONFIG['tasks'][args.task]
    pin = CONFIG['references'][args.reference]
    if args.task not in CONFIG[pin['suite']+'_suite']:
        parser.error('task not in this checkpoint suite')
    sys.path.insert(0, str(args.recipe_root / 'text/evaluation'))
    model = Model(pin)
    report = mt_cell(model, spec, args.limit) if args.task == 'mt_bench' else public_cell(
        model, args.task, spec, args.limit, args.config)
    result = {'protocol':PROTOCOL['id'], 'reference':args.reference, 'checkpoint':pin, 'task':args.task,
              'diagnostic_only':bool(args.limit or args.config), 'result':report}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'details'}), flush=True)


if __name__ == '__main__':
    main()
