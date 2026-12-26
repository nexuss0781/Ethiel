#!/usr/bin/env python3
"""Compile and verify the independent Ethiel corpus and exact training matrix."""
import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import nullcontext
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'configs/ethiel-grounded-135m.json'
AUDITS = {'rights', 'deduplication', 'benchmark_exclusion', 'human_review', 'tokenizer_training_split', 'holdout_isolation'}
ID = re.compile(r'[a-z][a-z0-9_-]{0,63}\Z')
HEX = re.compile(r'[a-f0-9]{64}\Z')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with tmp.open('x') as f:
            json.dump(obj, f, sort_keys=True, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def artifact(root, entry, verify=True):
    path = entry['path']
    rel = PurePosixPath(path)
    require(not rel.is_absolute() and rel.as_posix() == path and path not in ('', '.') and '..' not in rel.parts,
            'unsafe artifact path')
    require(HEX.fullmatch(entry['sha256']) and type(entry['bytes']) is int and entry['bytes'] > 0, 'invalid artifact receipt')
    f = (root / path).resolve(strict=True)
    require(f.is_relative_to(root.resolve()) and f.is_file() and f.stat().st_size == entry['bytes'], 'artifact shape/size drift')
    if verify:
        require(digest(f) == entry['sha256'], f'artifact digest drift: {rel.name}')
    return f


def fact(path, root):
    return {'path': path.resolve().relative_to(root.resolve()).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def tokenizer_fingerprint(path, vocab):
    with path.open('rb') as f:
        data = f.read(8 + 4 + 8 * 65536 + 8 + 1)
    require(len(data) == 20 + 8 * (vocab-263) and data[:8] == b'ETHBPE01' and
            struct.unpack_from('<I', data, 8)[0] == vocab-263, 'tokenizer is not the required native vocabulary')
    return str(struct.unpack_from('<Q', data, len(data)-8)[0])


def validate(cfg):
    t, m, sources = cfg['training'], cfg['model'], cfg['sources']
    require(cfg['schema'] == 'ethiel.grounded-campaign.v1' and cfg['comparator']['training_use'] is False and
            t['initialization'] == 'random' and t['backend'] == 'synchronized-pytorch-ddp', 'wrong campaign mode')
    for key in ('targets','targets_per_row','rows_per_step','ranks','micro_rows','rounds','save_every_steps'):
        require(type(t[key]) is int and t[key] > 0, f'invalid {key}')
    require(t['targets_per_row'] <= m['context'] and 263 <= m['vocab'] <= 65536 and m['dim'] % m['heads'] == 0 and
            m['heads'] % m['kv_heads'] == 0 and m['dim'] // m['heads'] % 2 == 0, 'invalid dense model geometry')
    d, h, k = m['dim'], m['hidden'], m['dim'] // m['heads'] * m['kv_heads']
    require(m['parameters'] == m['vocab']*d + d + m['layers']*(2*d*d + 2*d*k + 3*d*h + 2*d), 'model parameter count drift')
    step = t['targets_per_row'] * t['rows_per_step']
    require(t['targets'] % (step*t['rounds']) == 0 and t['rows_per_step'] % (t['ranks']*t['micro_rows']) == 0, 'round or rank split loses targets')
    require(0 < t['min_lr'] <= t['lr'] and 0 <= t['warmup_steps'] < t['targets']//step and t['clip_norm'] > 0,
            'invalid optimizer schedule')
    ids = {s['id'] for s in sources}
    require(len(ids) == len(sources) and all(ID.fullmatch(i) for i in ids) and
            sum(s['share'] for s in sources) == 100, 'invalid corpus shares')
    rows = t['targets'] // t['targets_per_row']
    require(rows % (100*t['rounds']) == 0, 'round does not contain whole source-mixing cycles')
    for s in sources:
        require(type(s['share']) is int and s['share'] > 0 and s['max_exposures'] in (1,2) and
                0 < s['unique_floor'] <= t['targets']*s['share']//100, 'invalid source limit')
    return t, m, sources


def plan(cfg):
    t, _, sources = validate(cfg)
    rows, width = t['targets']//t['targets_per_row'], t['targets_per_row']
    per_round = rows//t['rounds']
    used = Counter()
    cycle = []
    # Spread each quota across the cycle, rather than giving a rank only one source.
    for slot in range(100):
        s = max(sources, key=lambda s: ((slot+1)*s['share']-100*used[s['id']], s['id']))
        ident = s['id']
        cycle.append([ident, used[ident]])
        used[ident] += 1
    require(used == Counter({s['id']:s['share'] for s in sources}), 'source cycle count drift')
    rounds = []
    for i in range(t['rounds']):
        lo, hi = i*per_round, (i+1)*per_round
        rounds.append({'round': i+1, 'requires_round': i, 'start_row': lo, 'end_row': hi,
                       'start_step': lo//t['rows_per_step'], 'end_step': hi//t['rows_per_step'],
                       'targets': per_round*width, 'cumulative_targets': hi*width,
                       'sources': {s['id']: {'start': lo//100*s['share'], 'end': hi//100*s['share']} for s in sources}})
    return {'schema': 'ethiel.grounded-plan.v1', 'total_targets': t['targets'], 'total_rows': rows,
            'total_steps': rows//t['rows_per_step'], 'cycle': cycle, 'rounds': rounds,
            'prepare_matrix': [{'source':s['id']} for s in sources],
            'rank_matrix': [{'rank': i, 'rows_per_update':t['rows_per_step']//t['ranks']} for i in range(t['ranks'])]}


def intake(root, cfg, recipe_sha, receipts=True, raw_sources=None):
    data = read(root/'intake.json')
    require(data['schema'] == 'ethiel.grounded-intake.v1' and data['recipe_sha256'] == recipe_sha and
            data['status'] == 'approved', 'missing approved intake for the exact recipe')
    require(set(data['audits']) == AUDITS, 'incomplete intake audit evidence')
    for entry in data['audits'].values():
        artifact(root, entry, receipts)
    tok = artifact(root, data['tokenizer'], receipts)
    fp = tokenizer_fingerprint(tok, cfg['model']['vocab'])
    artifact(root, data['validation'], receipts)
    require(all(type(data['validation'][k]) is int and data['validation'][k]>0 for k in ('records','targets')),
            'missing validation counts')
    require(set(data['sources']) == {s['id'] for s in cfg['sources']}, 'missing approved source bucket')
    all_paths, all_hashes = set(), set()
    for source, entries in data['sources'].items():
        require(isinstance(entries, list) and entries, 'empty approved bucket')
        for entry in entries:
            require(entry['path'] not in all_paths and entry['sha256'] not in all_hashes, 'duplicate approved input shard')
            all_paths.add(entry['path']); all_hashes.add(entry['sha256'])
            if raw_sources is None or source in raw_sources:
                artifact(root, entry, False)
    return data, fp


def pack_bucket(root, cfg, recipe_sha, source, binary, *, input_window=None, native_env=None):
    data, fp = intake(root, cfg, recipe_sha, raw_sources=set() if input_window else {source})
    require(source in data['sources'], 'unknown approved source bucket')
    width = cfg['training']['targets_per_row']
    manifest_sha = digest(root/'intake.json')
    out = root/'packed'/source
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, entry in enumerate(data['sources'][source]):
        path, receipt = out/f'{i:06}.u16', out/f'{i:06}.json'
        if receipt.exists():
            shard = read(receipt)
            require(shard['input_sha256'] == entry['sha256'] and shard['intake_sha256'] == manifest_sha,
                    'stale packed receipt')
            require(artifact(root, shard) == path.resolve(), 'unexpected packed receipt name')
        else:
            window = input_window(entry) if input_window else nullcontext(artifact(root, entry))
            with window as f:
                result = subprocess.check_output([str(binary.resolve()), 'pack-targets', '--input', str(f),
                    '--tokenizer', str(root/data['tokenizer']['path']), '--out', str(path), '--targets-per-row', str(width)],
                    text=True, env=native_env)
            match = re.fullmatch(r'packed rows=(\d+) targets=(\d+) documents=(\d+) discarded_targets=(\d+)\n', result)
            require(match is not None, 'bad packing receipt')
            n, count, docs, dropped = map(int, match.groups())
            require(n>0 and count==n*width and docs>0 and 0<=dropped<width and path.stat().st_size==n*2*(width+1), 'packed counts drifted')
            shard = {**fact(path, root), 'rows':n, 'documents':docs, 'discarded_targets':dropped,
                     'input_sha256':entry['sha256'], 'intake_sha256':manifest_sha}
            dump(receipt, shard)
        rows.append(shard)
    dump(out/'bucket.json', {'source':source, 'intake_sha256':manifest_sha,
                              'tokenizer_fingerprint':fp, 'shards':rows})


def lock_corpus(root, cfg, recipe_sha, raw_sources=None):
    data, fp = intake(root, cfg, recipe_sha, raw_sources=raw_sources)
    width = cfg['training']['targets_per_row']
    manifest_sha = digest(root/'intake.json')
    sources, paths, hashes = {}, set(), set()
    for s in cfg['sources']:
        name = s['id']
        b = read(root/'packed'/name/'bucket.json')
        require(b['source'] == name and b['intake_sha256'] == manifest_sha and b['tokenizer_fingerprint'] == fp, 'wrong packed bucket identity')
        shards = b['shards']
        require([p['input_sha256'] for p in shards] == [p['sha256'] for p in data['sources'][name]], 'packed bucket does not cover approved inputs')
        rows = 0
        for shard in shards:
            require(type(shard['rows']) is int and shard['rows']>0 and shard['bytes']==shard['rows']*2*(width+1) and
                    shard['path'] not in paths and shard['sha256'] not in hashes, 'duplicate or malformed packed shard')
            paths.add(shard['path']); hashes.add(shard['sha256'])
            artifact(root, shard)
            rows += shard['rows']
        need = cfg['training']['targets']*s['share']//100//width
        require(rows*width >= s['unique_floor'] and need <= rows*s['max_exposures'], f'not enough unique eligible targets in {name}')
        sources[name] = {'rows': rows, 'consumed_rows':need, 'shards':shards}
    result = {'schema':'ethiel.grounded-lock.v1', 'recipe_sha256':recipe_sha, 'intake_sha256':manifest_sha,
              'tokenizer':data['tokenizer'], 'tokenizer_fingerprint':fp, 'validation':data['validation'], 'sources':sources}
    dump(root/'corpus.lock.json', result)
    return result


def read_lock(root, cfg, recipe_sha, expected_sha, verify=False, *, check_validation=True):
    path = root/'corpus.lock.json'
    require(HEX.fullmatch(expected_sha) and digest(path) == expected_sha, 'wrong immutable corpus lock hash')
    lock = read(path)
    require(lock['schema'] == 'ethiel.grounded-lock.v1' and lock['recipe_sha256'] == recipe_sha and
            digest(root/'intake.json') == lock['intake_sha256'] and set(lock['sources']) == {s['id'] for s in cfg['sources']}, 'corpus lock identity drift')
    for key in (('tokenizer','validation') if check_validation else ('tokenizer',)):
        artifact(root, lock[key], verify)
    width = cfg['training']['targets_per_row']
    for s in cfg['sources']:
        entry = lock['sources'][s['id']]
        need = cfg['training']['targets']*s['share']//100//width
        require(entry['consumed_rows'] == need and entry['rows'] == sum(x['rows'] for x in entry['shards']) and
                entry['rows']*width >= s['unique_floor'] and need <= entry['rows']*s['max_exposures'], 'locked bucket count mismatch')
        for shard in entry['shards']:
            require(shard['rows']>0 and shard['bytes']==shard['rows']*2*(width+1), 'invalid locked packed shape')
            if verify:
                artifact(root, shard)
    return lock


def locate(cycle, shares, starts, totals, row):
    name, offset = cycle[row%100]
    source_row = (row//100*shares[name] + offset) % totals[name]
    i = bisect_right(starts[name], source_row) - 1
    return name, i, source_row - starts[name][i]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('plan','pack','lock','verify'))
    p.add_argument('--recipe', type=Path, default=DEFAULT)
    p.add_argument('--root', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--source')
    p.add_argument('--binary', type=Path, default=ROOT/'build/ethiel')
    p.add_argument('--lock-sha256')
    a = p.parse_args()
    try:
        cfg = read(a.recipe); validate(cfg); recipe_sha = digest(a.recipe)
        if a.mode == 'plan':
            result = {**plan(cfg), 'recipe_sha256':recipe_sha}
            if a.out:
                dump(a.out,result)
            else:
                print(json.dumps(result))
        elif a.mode == 'pack':
            pack_bucket(a.root.resolve(), cfg, recipe_sha, a.source, a.binary)
        elif a.mode == 'lock':
            lock_corpus(a.root.resolve(), cfg, recipe_sha)
            print(digest(a.root/'corpus.lock.json'))
        else:
            read_lock(a.root.resolve(), cfg, recipe_sha, a.lock_sha256 or '', True)
            print('Verified corpus lock and every packed shard.')
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f'Grounded campaign blocked: {exc}') from None


if __name__ == '__main__':
    main()
