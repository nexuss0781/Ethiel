#!/usr/bin/env python3
"""Deposit a one-time final packet in an owner-only Hub dataset; log only its commitment."""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError

from conversation_suite import build, payload

REPO = 'Nexuss0781/ethiel-135m-final-eval-sealed'
PACKET = 'sealed-final.json'
COMMITMENT = 'commitment.json'


def main():
    token = os.environ.get('HF_TOKEN')
    if not token:
        raise SystemExit('Hugging Face credentials are unavailable on this runner.')
    api = HfApi(token=token)
    if api.whoami()['name'].casefold() != REPO.split('/')[0].casefold():
        raise SystemExit('Custodian identity does not match the designated Hub account.')
    api.create_repo(REPO, repo_type='dataset', private=True, exist_ok=True)
    info = api.dataset_info(REPO)
    if not info.private or info.id.casefold() != REPO.casefold():
        raise SystemExit('Refusing to deposit into any dataset without verified owner-only visibility.')
    # The vault must be invisible to unauthenticated readers before any test data is sent.
    try:
        api.dataset_info(REPO, token=False)
    except RepositoryNotFoundError:
        pass
    else:
        raise SystemExit('Anonymous access was not denied; no packet was deposited.')
    tree = set(api.list_repo_files(REPO, repo_type='dataset', revision=info.sha))
    if PACKET in tree or COMMITMENT in tree:
        if not {PACKET, COMMITMENT} <= tree:
            raise SystemExit('Incomplete existing deposit. Refusing to overwrite it.')
        rev = info.sha
    else:
        if tree - {'.gitattributes'}:
            raise SystemExit('Existing repository is not an empty vault. No packet was deposited.')
        packet = build('final', secrets.randbits(256))
        packet['salt'] = secrets.token_hex(32)
        clear = payload(packet)
        commitment = {'schema':packet['schema'],'split':packet['split'],'counts':packet['counts'],
                      'plaintext_sha256':hashlib.sha256(clear).hexdigest()}
        rev = api.create_commit(REPO, repo_type='dataset', revision='main', parent_commit=info.sha,
                                operations=[CommitOperationAdd(PACKET, clear),
                                            CommitOperationAdd(COMMITMENT, (json.dumps(commitment)+'\n').encode())],
                                commit_message='Seal final evaluation packet (do not use for training)').oid
    if not re.fullmatch('[0-9a-f]{40}', rev) or not api.dataset_info(REPO, revision=rev).private:
        raise SystemExit('Deposit readback failed privacy or revision verification.')
    stored = json.loads(Path(hf_hub_download(REPO, COMMITMENT, repo_type='dataset', revision=rev, token=token)).read_bytes())
    clear = Path(hf_hub_download(REPO, PACKET, repo_type='dataset', revision=rev, token=token)).read_bytes()
    if (hashlib.sha256(clear).hexdigest() != stored['plaintext_sha256'] or
            stored['split'] != 'final' or stored['counts'] != {'fact_flip':100,'unanswerable':50,'multiturn':100}):
        raise SystemExit('Deposited final packet failed hash or split verification.')
    record = {'repository':REPO,'revision':rev,**stored}
    print('::notice title=Private final packet verified::'+json.dumps(record, sort_keys=True))
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as f:
        f.write('Private final packet verified; no prompts or answers disclosed.\n\n```json\n'+json.dumps(record, indent=2)+'\n```\n')


if __name__ == '__main__':
    # Avoid rendering exception bodies from the Hub SDK into public Actions output.
    try:
        main()
    except Exception as error:
        code = getattr(getattr(error,'response',None),'status_code',None)
        raise SystemExit(f'Custodian deposit failed: {type(error).__name__}' + (f' (HTTP {code})' if code else '')) from None
