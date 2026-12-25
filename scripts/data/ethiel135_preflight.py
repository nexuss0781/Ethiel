#!/usr/bin/env python3
"""Recheck the locked pretraining data, then perform at most 64 CPU updates."""
import argparse
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

from verify_pilot_masks import expect, verify_file

PARAMETERS = 134_515_008
VOCAB = 49_152
UPDATES = 64
EVAL_RECORDS = 32
WORKERS = 20
GIB = 1 << 30


def fields(line):
    return dict(word.split('=', 1) for word in line.split() if '=' in word)


def select(log, prefix):
    return [fields(line) for line in log.splitlines() if line.startswith(prefix)]


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def run_pilot(args):
    lock = json.loads(args.lock.read_text())
    expect(lock['schema'] == 'ethiel.pilot-lock.v1', 'unexpected data lock schema')
    expect(sha256(args.data / 'pretraining-pilot-manifest.json') == lock['pretrainingManifestSha256'], 'pretraining manifest drift')
    expect(lock['tokenizer']['vocab'] == VOCAB, 'unexpected native vocabulary')
    tok = args.data / 'tokenizer.ethtok'
    verify_file(tok, lock['tokenizer'], 1, 256)
    for split, entry in lock['splits']['pretrain'].items():
        verify_file(args.data / f'{split}.ethdata', entry, 1, 256)
    for ctx, entry in lock['pretrainingValidationContexts'].items():
        verify_file(args.data / f'validation-{ctx}.ethdata', entry, 1, int(ctx))
    train = args.data / 'train.ethdata'
    val = args.data / 'validation.ethdata'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    expect(shutil.disk_usage(args.out.parent).free >= 6 * GIB, 'less than 6 GiB free for checkpoints')
    args.out.mkdir()
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', OMP_DYNAMIC='FALSE')
    measurements = {}

    def run(label, *argv):
        begin = time.monotonic()
        command = [str(args.bin.resolve()), *map(str, argv), '--tokenizer', str(tok), '--threads', '2']
        log = subprocess.check_output(command, text=True, env=env)
        measurements[label] = round(time.monotonic() - begin, 3)
        print(log, end='', flush=True)
        return log

    shard_dir = args.out / 'shards'
    run('shard', 'shard-data', '--data', train, '--out', shard_dir, '--count', WORKERS)
    shard_log = run('verify_shards', 'verify-shards', '--data', train, '--dir', shard_dir, '--count', WORKERS, '--max-target-gap', 256)
    [coverage] = select(shard_log, 'verified shards=')
    shards = select(shard_log, 'shard=')
    expect(len(shards) == WORKERS and [r['shard'] for r in shards] == [f'train-{i:02d}.ethdata' for i in range(WORKERS)],
           'invalid 20-job shard map')
    expect(int(coverage['records']) == lock['splits']['pretrain']['train']['records'] and
           int(coverage['targets']) == lock['splits']['pretrain']['train']['targets'], 'shard coverage differs from lock')
    for row in shards:
        row['sha256'] = sha256(shard_dir / row['shard'])
    assignment = {'schema':'ethiel.pretrain-shards.v1', 'count':WORKERS, 'coverage':coverage,
                  'sourceSha256':lock['splits']['pretrain']['train']['sha256'], 'tokenizerSha256':lock['tokenizer']['sha256'],
                  'assignmentSha256':sha256(shard_dir / 'train-shards.tsv'), 'files':shards}
    (args.out / 'shard-audit.json').write_text(json.dumps(assignment, indent=2)+'\n')
    print(f"::notice::20 data shards verified, each {coverage['min_targets']}–{coverage['max_targets']} targets, no missing or duplicated records.", flush=True)

    init = args.out / 'fresh.ethckpt'
    mid = args.out / 'step32.ethckpt'
    final = args.out / 'step64.ethckpt'
    run('initialize', 'init', '--config', args.config, '--out', init)
    [fresh] = select(run('inspect_init', 'inspect', '--checkpoint', init), 'phase=')
    for key, value in {'step':0, 'optimizer':0, 'parameters':PARAMETERS, 'vocab':VOCAB, 'context':2048, 'experts':1}.items():
        expect(int(fresh[key]) == value, f'fresh checkpoint mismatch: {key}')
    [before] = select(run('eval_initial', 'eval', '--data', val, '--checkpoint', init, '--limit', EVAL_RECORDS), 'eval step=')
    first = run('updates_1_32', 'pretrain', '--data', train, '--config', args.config, '--from', init, '--out', mid,
                '--until', UPDATES // 2, '--save-every', 0)
    init.unlink()
    [checkpoint] = select(run('inspect_midpoint', 'inspect', '--checkpoint', mid), 'phase=')
    expect(checkpoint['optimizer'] == '1' and int(checkpoint['step']) == UPDATES // 2, 'midpoint not resumable')
    second = run('updates_33_64', 'resume', '--data', train, '--from', mid, '--out', final,
                 '--until', UPDATES, '--save-every', 0)
    [restart] = select(second, 'pretrain parameters=')
    expect(int(restart['starting_step']) == UPDATES // 2, 'did not resume from midpoint')
    trace = select(first + second, 'train step=')
    expect([int(row['step']) for row in trace] == list(range(1, UPDATES + 1)), 'missing, duplicate, or excess updates')
    expect(all(int(row['targets']) > 0 and all(math.isfinite(float(row[key])) and float(row[key]) > 0
               for key in ('grad_norm', 'nll', 'lr')) for row in trace), 'nonfinite or zero update metrics')
    [finish] = select(run('inspect_final', 'inspect', '--checkpoint', final), 'phase=')
    expect(finish['optimizer'] == '1' and int(finish['step']) == UPDATES and finish['dataset'] == checkpoint['dataset'],
           'final checkpoint identity mismatch')
    [after] = select(run('eval_final', 'eval', '--data', val, '--checkpoint', final, '--limit', EVAL_RECORDS), 'eval step=')
    expect(before['targets'] == after['targets'] and int(before['records']) == int(after['records']) == EVAL_RECORDS
           and all(math.isfinite(float(row['nll'])) for row in (before, after)), 'incomparable validation readback')
    targets = sum(int(row['targets']) for row in trace)
    elapsed = measurements['updates_1_32'] + measurements['updates_33_64']
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    stats = {'schema':'ethiel.cpu-preflight.v1', 'configSha256':sha256(args.config), 'lockSha256':sha256(args.lock),
             'parameters':PARAMETERS, 'threads':2, 'step':UPDATES, 'targets':targets, 'secondsByStage':measurements,
             'targetsPerSecondIncludingCheckpointIO':round(targets / elapsed, 2), 'peakChildRssKiB':peak,
             'checkpointBytes':final.stat().st_size, 'checkpointSha256':sha256(final), 'datasetIdentity':finish['dataset'],
             'validationBefore':before, 'validationAfter':after, 'updates':trace}
    (args.out / 'preflight-audit.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(f"::notice::64 CPU updates verified (32 + resume + 32); {targets:,} targets in {elapsed:.2f}s, {targets/elapsed:.2f} targets/s, peak RSS {peak:,} KiB, checkpoint {final.stat().st_size:,} bytes.")
    print(f"::notice::Same {EVAL_RECORDS} held-out records: NLL {before['nll']} → {after['nll']}. Throughput preflight only, not a quality gate.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bin', type=Path, default=Path('build/ethiel'))
    parser.add_argument('--lock', type=Path, default=Path('configs/ethiel-135m-pilot-lock.json'))
    parser.add_argument('--config', type=Path, default=Path('configs/smollm2-shaped-135m-cpu.conf'))
    run_pilot(parser.parse_args())
