#!/usr/bin/env python3
"""Private checkpoint custody only. Never run an optimizer or benchmark here."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from ethiel135_preflight import sha256

REPO = 'Nexuss0781/ethiel-135m-private-training'


def require(ok, text):
    if not ok:
        raise RuntimeError(text)


def denied(error):
    return isinstance(error, HfHubHTTPError) and error.response is not None and error.response.status_code in {401,403,404}


def confirm_private(api, token):
    info = api.model_info(REPO, token=token)
    require(info.id.casefold() == REPO.casefold() and info.private is True, 'training custody destination is not private')
    try:
        HfApi().model_info(REPO, token=False)
    except HfHubHTTPError as e:
        require(denied(e), 'anonymous access check inconclusive')
    else:
        raise RuntimeError('anonymous access unexpectedly succeeded')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('provision','identity','store'))
    p.add_argument('--run', type=int, required=True)
    p.add_argument('--identity', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--tokenizer', type=Path)
    p.add_argument('--audit', type=Path)
    a = p.parse_args()
    token = os.environ.get('HF_TOKEN')
    require(token, 'missing private custody credential')
    require(a.run > 0, 'invalid run ID')
    api = HfApi(token=token)
    prefix = f'runs/gh-{a.run}/round-01'
    key_path = f'{prefix}/identity.txt'
    if a.mode == 'provision':
        api.create_repo(REPO, repo_type='model', private=True, exist_ok=True)
    confirm_private(api, token)
    if a.mode in ('provision','identity'):
        if a.mode == 'provision' and not api.file_exists(REPO, key_path, token=token):
            subprocess.run(['age-keygen', '-o', a.identity], check=True, stdout=subprocess.DEVNULL)
            # The run-specific identity stays in the access-controlled custody repository.
            api.upload_file(path_or_fileobj=a.identity, path_in_repo=key_path, repo_id=REPO,
                            commit_message=f'Provision encrypted worker handoff for run {a.run}')
        else:
            original = hf_hub_download(REPO, key_path, token=token)
            with open(a.identity, 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                with open(original, 'rb') as source:
                    shutil.copyfileobj(source, stream)
        if a.mode == 'provision':
            recipient = subprocess.check_output(['age-keygen', '-y', a.identity], text=True).strip()
            with open(os.environ['GITHUB_OUTPUT'], 'a') as stream:
                stream.write(f'recipient={recipient}\n')
            print('::notice::Private custody and anonymous denial verified. Workers receive only the public encryption recipient.')
        return

    audit = json.loads(a.audit.read_text())
    require(audit['schema'] == 'ethiel.matrix-assembly.v1' and audit['run'] == a.run and audit['owners'] == 20 and
            audit['status'] == 'assembled-unqualified' and sha256(a.tokenizer) == audit['tokenizerSha256'] and
            sha256(a.checkpoint) == audit['checkpoint']['sha256'], 'private handoff integrity failed')
    files = [('candidate.ethckpt',a.checkpoint),('tokenizer.ethtok',a.tokenizer),('assembly-audit.json',a.audit)]
    marker = f'{prefix}/assembly-audit.json'
    if api.file_exists(REPO, marker, token=token):
        info = api.model_info(REPO, token=token)
        revision = info.sha
    else:
        commit = api.create_commit(REPO, [CommitOperationAdd(path_in_repo=f'{prefix}/{name}',path_or_fileobj=path)
                                         for name,path in files], commit_message=f'Archive assembled candidate for run {a.run}')
        revision = commit.oid
    confirm_private(api, token)
    for name, path in files:
        saved = Path(hf_hub_download(REPO, f'{prefix}/{name}', revision=revision, token=token, force_download=True))
        require(sha256(saved) == sha256(path), 'private checkpoint readback digest mismatch')
    print(f'::notice::Privately stored and re-read the 20-owner candidate at revision {revision}; SHA-256 {audit["checkpoint"]["sha256"]}. Not promoted.')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        # Never include request headers, signed URLs, or identity material in the public log.
        status = getattr(getattr(e, 'response', None), 'status_code', None)
        diagnostic = str(e) if type(e) is RuntimeError else type(e).__name__
        raise SystemExit(f'Private training custody failed: {diagnostic}' + (f' (HTTP {status})' if status else '')) from None
