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
"""
import argparse
import collections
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


def build_bpr_index(users, y):
    """Groups train row-indices by user into flat arrays for O(1) vectorized
    (positive, negative) pair sampling. Only users with >=1 positive AND
    >=1 negative train row are eligible — a user with no contrast gives a
    pairwise loss nothing to learn from (same reasoning evaluate.py uses to
    exclude such users from GAUC).

    Returns a dict of arrays consumed by sample_bpr_batch().
    """
    pos_by_user = collections.defaultdict(list)
    neg_by_user = collections.defaultdict(list)
    for i, (u, lab) in enumerate(zip(users, y)):
        (pos_by_user if lab > 0.5 else neg_by_user)[u].append(i)
    eligible = [u for u in pos_by_user if u in neg_by_user]

    def flatten(by_user):
        starts, counts, flat = [], [], []
        for u in eligible:
            starts.append(len(flat)); counts.append(len(by_user[u])); flat.extend(by_user[u])
        return (np.array(flat, dtype=np.int64), np.array(starts, dtype=np.int64),
                np.array(counts, dtype=np.int64))

    pos_flat, pos_start, pos_count = flatten(pos_by_user)
    neg_flat, neg_start, neg_count = flatten(neg_by_user)
    return {"n_eligible": len(eligible),
            "pos_flat": pos_flat, "pos_start": pos_start, "pos_count": pos_count,
            "neg_flat": neg_flat, "neg_start": neg_start, "neg_count": neg_count}


def sample_bpr_batch(idx, rng, size):
    u = rng.integers(0, idx["n_eligible"], size=size)
    p_off = rng.integers(0, idx["pos_count"][u])
    n_off = rng.integers(0, idx["neg_count"][u])
    pos_rows = idx["pos_flat"][idx["pos_start"][u] + p_off]
    neg_rows = idx["neg_flat"][idx["neg_start"][u] + n_off]
    return pos_rows, neg_rows


def train_bpr(splits, model_name="fm", epochs=40, bs=8192, patience=4, seed=0,
              model_kwargs=None, verbose=True):
    """Same shape as train() (early stopping on validation primary, same
    checkpointing), but each step is a pairwise BPR update sampled within
    users instead of an i.i.d. pointwise batch. Pairs-per-epoch matches
    train()'s per-epoch row budget (len(ytr)) so the two are comparable."""
    model_kwargs = model_kwargs or {}
    enc, dim = encode(splits)
    Xtr, ytr, utr = enc['train']
    Xva, yva, uva = enc['valid']
    bpr_idx = build_bpr_index(utr, ytr)
    if verbose:
        print(f"  BPR-eligible users: {bpr_idx['n_eligible']} (of {len(set(utr))} train users)",
              file=sys.stderr)
    m = MODEL_REGISTRY[model_name](dim, seed=seed, **model_kwargs)
    rng = np.random.default_rng(seed)
    n_pairs_per_epoch = len(ytr)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        losses = []
        for _ in range(0, n_pairs_per_epoch, bs):
            pos_rows, neg_rows = sample_bpr_batch(bpr_idx, rng, bs)
            losses.append(m.step_bpr(Xtr[pos_rows], Xtr[neg_rows]))
        va = evaluate(uva, yva, m.predict(Xva))
        if verbose:
            print(f"  epoch {ep:2d} | bpr loss {np.mean(losses):.4f} | valid GAUC {va['GAUC']:.4f} "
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


def build_listwise_groups(users, y):
    """Groups train row-indices by user, keeping only users with >=2 rows
    AND >=1 positive (a group with 0 positives has no target distribution
    to normalize against, and a lone 1-row group contributes exactly 0
    gradient in step_listwise anyway — both filtered here purely to skip
    wasted compute, not for correctness).

    Returns a dict of per-user row-index arrays plus an ordered list of
    eligible user keys, consumed by sample_listwise_batch().
    """
    by_user = collections.defaultdict(list)
    for i, u in enumerate(users):
        by_user[u].append(i)
    npos = collections.Counter()
    for i, lab in enumerate(y):
        if lab > 0.5:
            npos[users[i]] += 1
    eligible = [u for u, rows in by_user.items() if len(rows) >= 2 and npos[u] >= 1]
    row_lists = [np.array(by_user[u], dtype=np.int64) for u in eligible]
    return {"n_eligible": len(eligible), "row_lists": row_lists}


def sample_listwise_batch(idx, rng, user_order, max_rows_per_user):
    """user_order: array of local eligible-user indices (one chunk of an
    epoch's shuffled permutation). For each, take up to max_rows_per_user
    of that user's train rows (all of them if fewer). Returns flat row
    indices into Xtr/ytr plus a parallel local group_id array."""
    rows_per_group, flat_rows = [], []
    for g, u in enumerate(user_order):
        rows_u = idx["row_lists"][u]
        if len(rows_u) > max_rows_per_user:
            rows_u = rng.choice(rows_u, size=max_rows_per_user, replace=False)
        flat_rows.append(rows_u)
        rows_per_group.append(len(rows_u))
    flat_rows = np.concatenate(flat_rows)
    group_id = np.repeat(np.arange(len(user_order)), rows_per_group)
    return flat_rows, group_id, len(user_order)


def train_listwise(splits, model_name="fm", epochs=40, users_per_batch=256,
                    max_rows_per_user=30, patience=4, seed=0, model_kwargs=None,
                    verbose=True):
    """Same early-stopping/checkpointing shape as train()/train_bpr(), but
    each step is a per-user listwise softmax-CE update (see
    model.step_listwise) instead of i.i.d. pointwise rows or random
    cross-user pairs. One epoch = one pass over all eligible users
    (users_per_batch at a time), analogous to train()'s one pass over all
    rows."""
    model_kwargs = model_kwargs or {}
    enc, dim = encode(splits)
    Xtr, ytr, utr = enc['train']
    Xva, yva, uva = enc['valid']
    lw_idx = build_listwise_groups(utr, ytr)
    if verbose:
        print(f"  listwise-eligible users: {lw_idx['n_eligible']} (of {len(set(utr))} train users)",
              file=sys.stderr)
    m = MODEL_REGISTRY[model_name](dim, seed=seed, **model_kwargs)
    rng = np.random.default_rng(seed)
    n_elig = lw_idx["n_eligible"]
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        user_perm = rng.permutation(n_elig); t0 = time.time()
        losses = []
        for i in range(0, n_elig, users_per_batch):
            chunk = user_perm[i:i + users_per_batch]
            flat_rows, group_id, n_groups = sample_listwise_batch(lw_idx, rng, chunk, max_rows_per_user)
            losses.append(m.step_listwise(Xtr[flat_rows], ytr[flat_rows], group_id, n_groups))
        va = evaluate(uva, yva, m.predict(Xva))
        if verbose:
            print(f"  epoch {ep:2d} | listwise loss {np.mean(losses):.4f} | valid GAUC {va['GAUC']:.4f} "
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


def build_history_table(user_col, author_col, dim, hist_len=20):
    """(dim+1, hist_len) int64 lookup table, indexed directly by encoded
    user_id, of that user's most recent (by row order, a file/date-order
    proxy) up-to-hist_len train-row author_ids, right-padded with pad_id
    = dim (a reserved row FMAttn appends to V/W and never trains — see
    FMAttn's docstring). Built once from TRAIN rows only; used unmodified
    to score valid/test rows too, which is fine since train precedes both
    in time (no leakage into what's actually graded — see FMAttn
    docstring for the one documented simplification this does carry)."""
    pad_id = dim
    by_user = collections.defaultdict(list)
    for u, a in zip(user_col.tolist(), author_col.tolist()):
        by_user[u].append(a)
    table = np.full((dim + 1, hist_len), pad_id, dtype=np.int64)
    for u, lst in by_user.items():
        recent = lst[-hist_len:]
        table[u, :len(recent)] = recent
    return table


def train_attn(splits, model_name="fm_attn", epochs=40, bs=8192, patience=4, seed=0,
                model_kwargs=None, verbose=True):
    """Same early-stopping/checkpointing shape as train(), but the model is
    FMAttn: the base FM step()/predict() are both overridden to add a
    target-attention term over the user's recent-author history (built
    once here via build_history_table, then handed to the model with
    set_history() — the model itself has no idea how the table was built,
    it just indexes it by encoded user_id each forward pass)."""
    model_kwargs = dict(model_kwargs or {})
    hist_len = model_kwargs.pop('hist_len', 20)
    enc, dim = encode(splits)
    Xtr, ytr, _ = enc['train']
    Xva, yva, uva = enc['valid']
    hist_table = build_history_table(Xtr[:, 0], Xtr[:, 2], dim, hist_len=hist_len)
    m = MODEL_REGISTRY[model_name](dim, seed=seed, hist_len=hist_len, **model_kwargs)
    m.set_history(hist_table)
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


def train_multitask(splits, model_name="fm_mtl", epochs=40, bs=8192, patience=4, seed=0,
                     model_kwargs=None, verbose=True):
    """Same early-stopping/checkpointing shape as train(), but each step
    jointly trains the main (long_view) and auxiliary (is_click) heads via
    FMMultiTask.step_multitask(). Validation is still scored on the main
    task only (m.predict == plain FM inference), consistent with what's
    actually graded."""
    from data import encode_aux
    model_kwargs = model_kwargs or {}
    enc, dim = encode(splits)
    Xtr, ytr, _ = enc['train']
    Xva, yva, uva = enc['valid']
    aux_tr = encode_aux(splits)['train']
    m = MODEL_REGISTRY[model_name](dim, seed=seed, **model_kwargs)
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(ytr)); t0 = time.time()
        losses = [m.step_multitask(Xtr[idx[i:i + bs]], ytr[idx[i:i + bs]], aux_tr[idx[i:i + bs]])
                  for i in range(0, len(idx), bs)]
        va = evaluate(uva, yva, m.predict(Xva))
        if verbose:
            print(f"  epoch {ep:2d} | main loss {np.mean(losses):.4f} | valid GAUC {va['GAUC']:.4f} "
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


def train_attn_multitask(splits, model_name="fm_attn_mtl", epochs=40, bs=8192, patience=4, seed=0,
                          model_kwargs=None, verbose=True):
    """Combines train_attn() and train_multitask(): FMAttnMTL jointly trains
    main (long_view, + attention over history) and auxiliary (is_click,
    plain pointwise) heads on shared V. Validation still scored on the main
    task only, same as every other train_*()."""
    from data import encode_aux
    model_kwargs = dict(model_kwargs or {})
    hist_len = model_kwargs.pop('hist_len', 20)
    enc, dim = encode(splits)
    Xtr, ytr, _ = enc['train']
    Xva, yva, uva = enc['valid']
    aux_tr = encode_aux(splits)['train']
    hist_table = build_history_table(Xtr[:, 0], Xtr[:, 2], dim, hist_len=hist_len)
    m = MODEL_REGISTRY[model_name](dim, seed=seed, hist_len=hist_len, **model_kwargs)
    m.set_history(hist_table)
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(ytr)); t0 = time.time()
        losses = [m.step_attn_multitask(Xtr[idx[i:i + bs]], ytr[idx[i:i + bs]], aux_tr[idx[i:i + bs]])
                  for i in range(0, len(idx), bs)]
        va = evaluate(uva, yva, m.predict(Xva))
        if verbose:
            print(f"  epoch {ep:2d} | main loss {np.mean(losses):.4f} | valid GAUC {va['GAUC']:.4f} "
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


def train_deep(splits, model_name="fm_deep", epochs=40, bs=8192, patience=4, seed=0,
                model_kwargs=None, verbose=True):
    """Same shape as train(), model is FMDeepFM (FM + small nonlinear
    interaction head on the concatenated field embeddings)."""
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


def train_deep_multitask(splits, model_name="fm_deep_mtl", epochs=40, bs=8192, patience=4, seed=0,
                          model_kwargs=None, verbose=True):
    """Combines train_deep() and train_multitask(): FMDeepMTL jointly
    trains main (long_view, + DNN interaction head) and auxiliary
    (is_click, plain pointwise) heads on shared V."""
    from data import encode_aux
    model_kwargs = model_kwargs or {}
    enc, dim = encode(splits)
    Xtr, ytr, _ = enc['train']
    Xva, yva, uva = enc['valid']
    aux_tr = encode_aux(splits)['train']
    m = MODEL_REGISTRY[model_name](dim, seed=seed, **model_kwargs)
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(ytr)); t0 = time.time()
        losses = [m.step_deep_multitask(Xtr[idx[i:i + bs]], ytr[idx[i:i + bs]], aux_tr[idx[i:i + bs]])
                  for i in range(0, len(idx), bs)]
        va = evaluate(uva, yva, m.predict(Xva))
        if verbose:
            print(f"  epoch {ep:2d} | main loss {np.mean(losses):.4f} | valid GAUC {va['GAUC']:.4f} "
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


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='./KuaiRand-Pure/data')
    ap.add_argument('--model', default='fm')
    ap.add_argument('--loss', default='pointwise',
                     choices=['pointwise', 'bpr', 'multitask', 'listwise', 'attn', 'attn_multitask',
                              'deep', 'deep_multitask'],
                     help='pointwise logloss (official baseline), pairwise BPR ranking loss, '
                          'multi-task (long_view + is_click, shared embeddings), listwise '
                          '(per-user softmax cross-entropy), attn (target-attention over '
                          "user's recent author history), attn_multitask (both combined), or "
                          'deep (DeepFM-style nonlinear interaction head)')
    ap.add_argument('--hist_len', type=int, default=None,
                     help='attn only: max history length per user, default 20')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=None, help='overrides FM default (0.001) if set')
    ap.add_argument('--l2', type=float, default=None, help='overrides FM default (1e-6) if set')
    ap.add_argument('--aux_weight', type=float, default=None,
                     help='multitask only: weight on the auxiliary (is_click) loss, default 0.3')
    ap.add_argument('--save_checkpoint', default=None,
                     help='path to pickle the winning model state + config, '
                          'for pipeline/submit.py to load later')
    a = ap.parse_args()

    print(f"loading {a.data_dir} ...", file=sys.stderr)
    splits = load(a.data_dir)
    print({k: len(v) for k, v in splits.items()}, file=sys.stderr)

    model_kwargs = {}
    if a.lr is not None:
        model_kwargs['lr'] = a.lr
    if a.l2 is not None:
        model_kwargs['l2'] = a.l2
    if a.aux_weight is not None:
        model_kwargs['aux_weight'] = a.aux_weight
    if a.hist_len is not None:
        model_kwargs['hist_len'] = a.hist_len

    model_name = a.model
    if a.loss == 'multitask' and model_name == 'fm':
        model_name = 'fm_mtl'  # 'fm' has no step_multitask; auto-switch unless user overrode --model
    if a.loss == 'attn' and model_name == 'fm':
        model_name = 'fm_attn'  # 'fm' has no set_history/attention step; auto-switch unless overridden
    if a.loss == 'attn_multitask' and model_name == 'fm':
        model_name = 'fm_attn_mtl'
    if a.loss == 'deep' and model_name == 'fm':
        model_name = 'fm_deep'
    if a.loss == 'deep_multitask' and model_name == 'fm':
        model_name = 'fm_deep_mtl'

    train_fn = {'bpr': train_bpr, 'multitask': train_multitask,
                'listwise': train_listwise, 'attn': train_attn,
                'attn_multitask': train_attn_multitask, 'deep': train_deep,
                'deep_multitask': train_deep_multitask}.get(a.loss, train)
    m, valid_metrics, dim = train_fn(splits, model_name=model_name, epochs=a.epochs, seed=a.seed,
                                      model_kwargs=model_kwargs)

    if a.save_checkpoint:
        with open(a.save_checkpoint, 'wb') as fh:
            pickle.dump({
                "model_name": model_name,
                "dim": dim,
                "state": m.state(),
                "valid_metrics": valid_metrics,
            }, fh)

    # Last stdout line = what agent/orchestrator.py parses. Valid-only, by design.
    # default=float handles numpy scalar types (e.g. float32) that evaluate.py's
    # arithmetic can produce and that json.dumps can't serialize natively.
    print(json.dumps({"valid": valid_metrics, "primary": valid_metrics["primary"]}, default=float))
