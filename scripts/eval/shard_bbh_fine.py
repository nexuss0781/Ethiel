#!/usr/bin/env python3
"""Split frozen BBH by whole configs across nine bounded CPU jobs."""
import shard_reference as worker
from reference import CONFIG


def bbh_plan(task, i):
    if task != 'bbh' or not 0 <= i < 9:
        raise ValueError('This runner accepts only BBH shards 0–8')
    return CONFIG['tasks']['bbh']['configs'][i::9], None


if __name__ == '__main__':
    worker.N_SHARDS = 9
    worker.plan = bbh_plan
    worker.main()
