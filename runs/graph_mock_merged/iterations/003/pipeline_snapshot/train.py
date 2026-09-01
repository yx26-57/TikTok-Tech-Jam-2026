"""Training entrypoint — this is what agent/orchestrator.py runs each
iteration.

IMPORTANT: this script reports VALID metrics only. That is not an
oversight — the challenge rule is "the agent develops using only the
training split and the public validation feedback; it never has access
to the hidden test set." Even though the local KuaiRand-Pure download
happens to contain the test-date rows too (for the starter kit's own
self-check convenience), the iteration loop must never read them: doing
so would let the agent implicitly overfit to test through repeated
probing. Test-split scoring happens exactly once, after convergence, via
pipeline/submit.py — outside this loop, not fed back into any prompt.

Prints exactly one JSON line to stdout as the LAST line of output; stderr
carries the human-readable epoch log. agent/orchestrator.py parses only
that last stdout line.

CLI CONTRACT WITH agent/orchestrator.py: the orchestrator always invokes
this script with --model NAME --loss NAME --seed N (see agent/prompts.py's
MODEL:/LOSS: response fields). Only 'pointwise' is wired up below for now
— if you (the agent) add a new training loop (a new loss/paradigm, e.g.
something needing per-user grouped batches instead of i.i.d. rows), add it
to TRAIN_FN_REGISTRY below and to the --loss argparse choices, both in the
SAME file edit, or the harness will reject your own next run before it
even starts. IMPORTANT: every TRAIN_FN_REGISTRY function's signature is
`fn(enc, dim, model_name=..., epochs=..., seed=...)` — PRE-ENCODED data,
not raw `splits` — see the load+encode caching note below; a new training
loop must accept `(enc, dim)`, not call `encode()` itself.

PERFORMANCE NOTE (added after profiling a real autonomous run): load() +
encode() together took ~13-17s per call — CSV parsing + rebuilding the
categorical vocabulary from scratch — and this script is invoked as a
fresh subprocess for EVERY seed of EVERY iteration, so that overhead was
paid repeatedly, compounding with the harness's own 3-seed-per-candidate
evaluation. __main__ below now caches the (enc, dim) result to
`{data_dir}/.encoded_cache/<hash>.pkl`, keyed by a hash of data.py's own
current source (so any edit to load()/encode() — e.g. adding a feature —
automatically invalidates the cache; no manual cache-busting needed — see
load_encode_cached()'s docstring for a real bug this caught during
testing). The cache lives next to the dataset (not inside pipeline/), so
it's shared correctly across the live pipeline/ dir and every run's
_scratch/ copy alike, and never gets swept into a run's pipeline_snapshot/.
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from data import load, encode
from evaluate import evaluate
from model import MODEL_REGISTRY


def load_encode_cached(data_dir):
    """load(data_dir) + encode(splits), cached on disk keyed by this
    file's own source hash — see the PERFORMANCE NOTE in the module
    docstring. Falls back silently to the uncached path on any cache
    read/write error (e.g. a race between concurrent seeds, a read-only
    filesystem) — correctness never depends on the cache."""
    cache_dir = Path(data_dir) / ".encoded_cache"
    # Hash data.py (the sibling of whichever train.py is currently running —
    # correctly resolves to the live pipeline/ copy or a run's _scratch/
    # copy alike) because THAT is what determines load()/encode()'s output.
    # BUG FOUND DURING TESTING: an earlier version of this hashed
    # train.py's own source instead — since editing data.py to add a
    # feature doesn't change train.py at all, that version silently kept
    # serving the OLD (pre-edit) cached encoding after a real feature
    # change, which would have been a serious, silent correctness bug once
    # the agent started editing data.py. Confirmed fixed by manually
    # editing data.py and checking the cache key actually changes.
    data_py = Path(__file__).parent / "data.py"
    key = hashlib.sha256(data_py.read_bytes()).hexdigest()[:16]
    cache_file = cache_dir / f"{key}.pkl"
    try:
        if cache_file.exists():
            with open(cache_file, "rb") as fh:
                enc, dim = pickle.load(fh)
            print(f"  (loaded cached encoded data: {cache_file})", file=sys.stderr)
            return enc, dim
    except Exception as e:
        print(f"  (cache read failed, recomputing: {e})", file=sys.stderr)

    splits = load(data_dir)
    enc, dim = encode(splits)
    try:
        cache_dir.mkdir(exist_ok=True)
        tmp = cache_file.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump((enc, dim), fh)
        tmp.replace(cache_file)  # atomic — safe if another seed's subprocess writes concurrently
    except Exception as e:
        print(f"  (cache write failed, continuing without it: {e})", file=sys.stderr)
    return enc, dim


def train(enc, dim, model_name="fm", epochs=40, bs=8192, patience=4, seed=0,
          model_kwargs=None, verbose=True):
    model_kwargs = model_kwargs or {}
    Xtr, ytr, _ = enc['train']
    Xva, yva, uva = enc['valid']
    m = MODEL_REGISTRY[model_name](dim, seed=seed, **model_kwargs)
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(ytr)); t0 = time.time()
        losses = [m.step(Xtr[idx[i:i + bs]], ytr[idx[i:i + bs]]) for i in range(0, len(idx), bs)]
        va = evaluate(uva, yva, m.predict(Xva))
        if verbose:
            print(f"  epoch {ep:2d} | loss {np.mean(losses):.4f} | valid GAUC {va['GAUC']:.4f} "
                  f"nDCG@5 {va['nDCG@5']:.4f} primary {va['primary']:.4f} | {time.time()-t0:.1f}s",
                  file=sys.stderr)
        if va['primary'] > best + 1e-5:
            best, bad = va['primary'], 0
            best_state = m.state()
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stop at epoch {ep}", file=sys.stderr)
                break
    m.load_state(best_state)
    return m, evaluate(uva, yva, m.predict(Xva)), dim


# Maps --loss value -> training-loop function. 'pointwise' (the only entry
# so far) is the plain i.i.d.-batch loop above. Add new entries here (and
# to the --loss choices below) in the same edit that adds a new loop.
TRAIN_FN_REGISTRY = {"pointwise": train}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='./KuaiRand-Pure/data')
    ap.add_argument('--model', default='fm')
    ap.add_argument('--loss', default='pointwise', choices=list(TRAIN_FN_REGISTRY.keys()))
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_checkpoint', default=None,
                     help='path to pickle the winning model state + config, '
                          'for pipeline/submit.py to load later')
    a = ap.parse_args()

    print(f"loading {a.data_dir} ...", file=sys.stderr)
    t0 = time.time()
    enc, dim = load_encode_cached(a.data_dir)
    print(f"  loaded+encoded in {time.time()-t0:.1f}s "
          f"(train={len(enc['train'][1])} valid={len(enc['valid'][1])} dim={dim})", file=sys.stderr)

    train_fn = TRAIN_FN_REGISTRY[a.loss]
    m, valid_metrics, dim = train_fn(enc, dim, model_name=a.model, epochs=a.epochs, seed=a.seed)

    if a.save_checkpoint:
        with open(a.save_checkpoint, 'wb') as fh:
            pickle.dump({
                "model_name": a.model,
                "dim": dim,
                "state": m.state(),
                "valid_metrics": valid_metrics,
            }, fh)

    # Last stdout line = what agent/orchestrator.py parses. Valid-only, by design.
    # default=float handles numpy scalar types (e.g. float32) that evaluate.py's
    # arithmetic can produce and that json.dumps can't serialize natively.
    print(json.dumps({"valid": valid_metrics, "primary": valid_metrics["primary"]}, default=float))
