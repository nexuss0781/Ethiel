"""Round-major private transport (one packed object per round, no optimizer)."""

from campaign import artifact, dump, fact, require
from native_cpu import Bucket, rows_for


def build_round(root, out, plan, lock, rnd):
    width = 2 * (plan['width'] + 1)
    buckets = {key: Bucket(root, src, width) for key, src in lock['sources'].items()}
    target = out / f'bundles/{rnd:04}.u16'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('wb') as f:
        for owner in plan['owner_matrix']:
            windows, lo, hi = rows_for(plan, rnd, owner)
            chunks = {key: iter(range(start, end)) for key, (start, end) in windows.items()}
            data = {key: bucket.extract(*windows[key]) for key, bucket in buckets.items()}
            for row in range(lo, hi):
                key = plan['cycle'][row % 100]
                i = (next(chunks[key]) - windows[key][0]) * width
                f.write(data[key][i:i+width])
            require(all(next(cursor, None) is None for cursor in chunks.values()), 'round bundle coverage drift')
    entry = fact(target, out)
    check_entry(plan, rnd, entry)
    return entry


def check_entry(plan, rnd, entry):
    require(1 <= rnd <= len(plan['rounds']), 'invalid bundle round')
    window = plan['rounds'][rnd - 1]
    require(entry['path'] == f'bundles/{rnd:04}.u16' and entry['bytes'] ==
            2 * (plan['width'] + 1) * window['owner_records'] * len(plan['owner_matrix']), 'wrong round bundle geometry')


def owner_bytes(root, plan, rnd, owner, entry):
    require(owner in plan['owner_matrix'], 'invalid owner')
    check_entry(plan, rnd, entry)
    n = entry['bytes'] // len(plan['owner_matrix'])
    with artifact(root, entry).open('rb') as f:
        f.seek(owner * n)
        data = f.read(n)
    require(len(data) == n, 'short owner window')
    return data


def seal_index(root, plan, lock_sha, entries, *, verify_files=True):
    require(len(entries) == len(plan['rounds']), 'incomplete round bundle index')
    for rnd, entry in enumerate(entries, 1):
        check_entry(plan, rnd, entry)
        if verify_files:
            artifact(root, entry)
    path = root / 'bundle-index.json'
    dump(path, {'schema': 'ethiel.grounded-native-bundles.v1', 'lock_sha256': lock_sha, 'rounds': entries})
    return path
