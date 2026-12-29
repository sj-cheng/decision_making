"""Explicit factory bindings. No policy is instantiated or evaluated here."""
import json
from pathlib import Path
from typing import Callable

from e87_p1.evaluation import Method, fingerprint

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SOURCES = PROJECT/'current/E系列实验输出/e56_1000_cruise/e87/p1_sources'


def b2():
    return Method('B2-common', fingerprint(HERE.parent/'e87_body.py'), None)


def voronoi():
    from e87_p1.voronoi import VoronoiAdapter
    return Method('Pierson-local', fingerprint(HERE/'voronoi.py'), lambda i, seed: VoronoiAdapter(),
                  deterministic_law=True)


def dacoop():
    """Prepare the published single-checkpoint transfer. No seed replicas."""
    from e87_p1.dacoop.adapter import DacoopAdapter, REVISION
    meta = json.loads((HERE/'dacoop/upstream.json').read_text())
    path = SOURCES/'dacoop'/meta['published_weights']
    digest = fingerprint(path)
    if digest!=meta['weights_sha256'] or meta['commit']!=REVISION:
        raise ValueError('unexpected DACOOP-A artifact')
    return Method('DACOOP-A-local', REVISION,
                  lambda i, seed: DacoopAdapter.from_checkpoint(path), digest, single_checkpoint=True)


def rmappo(checkpoint):
    from e87_p1.rmappo import RecurrentAdapter, REVISION
    return Method('R-MAPPO-local', REVISION, lambda i, seed: RecurrentAdapter(checkpoint),
                  fingerprint(checkpoint))


def nte(checkpoint, build_learner: Callable):
    """build_learner(path, agent_id, seed) must bind a ported local search."""
    from e87_p1.nte import NTEAdapter
    revision = json.loads((HERE/'nte/upstream.json').read_text())['commit']
    if not callable(build_learner):
        raise TypeError('requires an adapted learner')
    return Method('G3-NTE-local', revision,
                  lambda i, seed: NTEAdapter(build_learner(checkpoint, i, seed)), fingerprint(checkpoint))


def psto(checkpoint, build_modules: Callable):
    """build_modules() returns fresh encoder, beta_actor, lstm keyword arguments."""
    from e87_p1.psto.adapter import PstoAdapter, REVISION
    if not callable(build_modules):
        raise TypeError('requires matching ground-policy modules')
    return Method('PSTO-ground-local', REVISION,
                  lambda i, seed: PstoAdapter.from_checkpoint(checkpoint, **build_modules()),
                  fingerprint(checkpoint))
