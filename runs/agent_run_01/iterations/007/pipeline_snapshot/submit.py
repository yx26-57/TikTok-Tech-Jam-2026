"""Generate + validate the final submission CSV.

Used exactly ONCE per run, after the orchestrator has converged and you've
picked the validation-best checkpoint — never inside the iteration loop.
Loads a checkpoint saved by pipeline/train.py --save_checkpoint, scores the
requested split, and writes the official row_id,user_id,video_id,score
format.
"""
import argparse
import csv
import pickle

from data import load, encode
from evaluate import evaluate
from model import MODEL_REGISTRY

HEADER = ['row_id', 'user_id', 'video_id', 'score']


def write_submission(path, rows, scores):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for i, (x, s) in enumerate(zip(rows, scores)):
            w.writerow([i, x[1], x[2], f"{float(s):.6g}"])


def read_submission(path, rows):
    """Reads + validates alignment; raises a readable error on any mismatch."""
    with open(path, newline='') as fh:
        r = csv.reader(fh)
        head = next(r, None)
        if head != HEADER:
            raise ValueError(f"header must be {','.join(HEADER)}, got {head}")
        scores, n = [], 0
        for ln, rec in enumerate(r, start=2):
            if len(rec) != 4:
                raise ValueError(f"line {ln} has {len(rec)} fields, expected 4")
            rid, uid, vid, sc = rec
            if int(rid) != n:
                raise ValueError(f"line {ln} row_id={rid}, expected {n} (must be 0-based, contiguous)")
            if n >= len(rows):
                raise ValueError(f"submission has more rows than eval split ({len(rows)})")
            if uid != rows[n][1] or vid != rows[n][2]:
                raise ValueError(f"line {ln} misaligned: submitted ({uid},{vid}), "
                                  f"eval split row {n} is ({rows[n][1]},{rows[n][2]})")
            try:
                v = float(sc)
            except ValueError:
                raise ValueError(f"line {ln} score not numeric: {sc!r}")
            if v != v or v in (float('inf'), float('-inf')):
                raise ValueError(f"line {ln} score is NaN/Inf, not allowed")
            scores.append(v); n += 1
    if n != len(rows):
        raise ValueError(f"submission has {n} rows, eval split has {len(rows)}")
    return scores


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--data_dir', default='./KuaiRand-Pure/data')
    ap.add_argument('--split', default='test', choices=['valid', 'test'])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--make', action='store_true', help='score --split using --checkpoint')
    g.add_argument('--check', action='store_true', help='validate format + alignment only')
    g.add_argument('--score', action='store_true', help='validate and score (local sanity check)')
    ap.add_argument('--checkpoint', default=None, help='path saved by train.py --save_checkpoint')
    a = ap.parse_args()

    splits = load(a.data_dir)
    rows = splits[a.split]

    if a.make:
        if not a.checkpoint:
            raise SystemExit('--make requires --checkpoint <path from train.py --save_checkpoint>')
        with open(a.checkpoint, 'rb') as fh:
            ckpt = pickle.load(fh)
        enc, dim = encode(splits)
        X, y, u = enc[a.split]
        m = MODEL_REGISTRY[ckpt['model_name']](dim)
        m.load_state(ckpt['state'])
        write_submission(a.path, rows, m.predict(X))
        print(f"wrote {a.path}: {len(rows):,} rows (split={a.split}, "
              f"model={ckpt['model_name']}, checkpoint valid primary={ckpt['valid_metrics']['primary']:.4f})")
    else:
        scores = read_submission(a.path, rows)
        print(f"format + alignment OK: {len(scores):,} rows, split={a.split}")
        if a.score:
            r = evaluate([x[1] for x in rows], [x[6] for x in rows], scores)
            print(f"  GAUC {r['GAUC']:.4f} | nDCG@5 {r['nDCG@5']:.4f} | primary {r['primary']:.4f}")
