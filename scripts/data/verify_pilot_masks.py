#!/usr/bin/env python3
"""Verify each serialized mask against the ETHDATA1 format and phase semantics."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from struct import unpack


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, phase, context):
    with path.open('rb') as stream:
        expect(stream.read(8) == b'ETHDATA1', 'bad dataset magic')
        expect(unpack('<II', stream.read(8)) == (phase, context), 'bad phase/context')
        expect(len(stream.read(8)) == 8, 'missing tokenizer identity')
        records = targets = 0
        while (length := unpack('<I', stream.read(4))[0]):
            expect(2 <= length <= context + 1, 'invalid record length')
            tokens = unpack(f'<{length}I', stream.read(4 * length))
            mask = stream.read(length)
            expect(len(mask) == length, 'truncated mask')
            if phase == 1:
                expected = b'\0' + b'\1' * (length - 1)
            else:
                expect(tokens[0] == 1, 'SFT must start with BOS')
                expected = bytearray(length)
                pos = 1
                role = 4
                if tokens[pos] == 3:
                    pos = verify_turn(tokens, expected, pos, 3)
                while pos < length:
                    pos = verify_turn(tokens, expected, pos, role)
                    role = 5 if role == 4 else 4
                expect(role == 4 and tokens[-1] == 6, 'SFT must end with assistant/EOT')
            expect(mask == expected and any(mask), 'incorrect target mask')
            records += 1
            targets += sum(mask)
        expect(unpack('<QQ', stream.read(16))[0] == records and not stream.read(1), 'bad footer')
        return records, targets


def verify_turn(tokens, expected, pos, role):
    expect(tokens[pos] == role, 'unexpected SFT role')
    end = pos + 1
    while end < len(tokens) and tokens[end] >= 7:
        end += 1
    expect(end > pos + 1 and end < len(tokens) and tokens[end] == 6, 'empty or unterminated SFT turn')
    if role == 5:
        expected[pos + 1:end + 1] = b'\1' * (end - pos)
    return end + 1


def verify_file(path, data, phase, context):
    with path.open('rb') as stream:
        expect(path.stat().st_size == data['bytes'] and file_digest(stream, 'sha256').hexdigest() == data['sha256'],
               f'{path.name} artifact hash or size mismatch')
    if path.suffix == '.ethdata':
        expect(verify(path, phase, context) == (data['records'], data['targets']), f'{path.name} manifest count mismatch')


def main(root, lock_path=None):
    lock = json.loads(lock_path.read_text()) if lock_path else None
    if lock_path is not None:
        expect(isinstance(lock, dict) and lock.get('schema') == 'ethiel.pilot-lock.v1', 'wrong lock schema')
    for name, phase, context, prefix in [('pretraining', 1, 256, ''), ('sft', 2, 512, 'sft-')]:
        manifest_path = root / f'{name}-pilot-manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if lock is not None:
            with manifest_path.open('rb') as stream:
                expect(file_digest(stream, 'sha256').hexdigest() == lock[f'{name}ManifestSha256'],
                       f'{name} manifest differs from the frozen lock')
        expect(set(manifest['files']) == {'train', 'validation', 'test'} | ({'tokenizer'} if phase == 1 else set()),
               f'{name} missing or unexpected artifact')
        for key, data in manifest['files'].items():
            path = root / ('tokenizer.ethtok' if key == 'tokenizer' else f'{prefix}{key}.ethdata')
            verify_file(path, data, phase, context)
        if phase == 1:
            variants = manifest['validationContexts']
            expect(set(variants) == {'512', '2048'}, 'missing validation context variant')
            ref = manifest['files']['validation']
            for ctx, data in variants.items():
                expect(all(data[k] == ref[k] for k in ('targets', 'selectionSha256')), 'validation variant changed membership')
                verify_file(root / f'validation-{ctx}.ethdata', data, phase, int(ctx))
    if lock is not None:
        print('Both prepared manifests match the frozen pilot lock.')
    print('::notice::Independently verified all native pretraining and SFT masks and manifest totals.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--lock', type=Path, help='require the exact frozen audit manifests before readback')
    args = parser.parse_args()
    main(args.directory, args.lock)
