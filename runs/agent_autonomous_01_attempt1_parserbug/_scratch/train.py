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
even starts.
"""
import argparse
import json
import pickle
import sys
import time

import numpy as np

from data import load, encode
from evaluate import evaluate
from model import MODEL_REGISTRY


def train(splits, model_name="fm", epochs=40, bs=8192, patience=4, seed=0,
          model_kwargs=None, verbose=True):
    model_kwargs = model_kwargs or {}
    enc, dim = encode(splits)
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
    splits = load(a.data_dir)
    print({k: len(v) for k, v in splits.items()}, file=sys.stderr)

    train_fn = TRAIN_FN_REGISTRY[a.loss]
    m, valid_metrics, dim = train_fn(splits, model_name=a.model, epochs=a.epochs, seed=a.seed)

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
