"""TensorFlow/Keras cross-check of run_deep_mlp.py's PyTorch result — same
architecture (single shared embedding table + [256,128,64] MLP with
BatchNorm/Dropout), different framework. Purpose: confirm the PyTorch
number isn't a framework-specific artifact (bug, initialization quirk,
optimizer default difference) rather than a genuine architecture result —
the framework itself shouldn't change what's achievable, only the
architecture/features do, so if the two disagree substantially that's a
signal to dig into why, not evidence one framework is 'better'."""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # quiet TF's info/warning spam

import numpy as np
import tensorflow as tf
from tensorflow import keras

from _common import load_data, evaluate, summarize_and_save, SEEDS


def build_model(dim, n_fields, k=32, hidden=(256, 128, 64), dropout=0.2):
    inp = keras.Input(shape=(n_fields,), dtype="int32")
    emb = keras.layers.Embedding(dim, k)(inp)              # (B, F, k)
    x = keras.layers.Flatten()(emb)                        # (B, F*k)
    for h in hidden:
        x = keras.layers.Dense(h)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)
        x = keras.layers.Dropout(dropout)(x)
    out = keras.layers.Dense(1)(x)
    return keras.Model(inp, out)


def main():
    X_train, y_train, X_valid, y_valid, users_valid, dim = load_data()
    n_fields = X_train.shape[1]
    t0 = time.time()
    primaries, gaucs, ndcgs = [], [], []
    for seed in SEEDS:
        tf.random.set_seed(seed)
        model = build_model(dim, n_fields)
        model.compile(optimizer=keras.optimizers.Adam(1e-3, weight_decay=1e-6),
                      loss=keras.losses.BinaryCrossentropy(from_logits=True))
        best_primary, best = -1.0, None
        for epoch in range(6):
            model.fit(X_train.astype(np.int32), y_train.astype(np.float32),
                      batch_size=4096, epochs=1, shuffle=True, verbose=0)
            scores = model.predict(X_valid.astype(np.int32), batch_size=200_000, verbose=0).ravel()
            m = evaluate(users_valid, y_valid.tolist(), scores.tolist())
            print(f"    seed {seed} epoch {epoch}: valid primary={m['primary']:.5f}", flush=True)
            if m["primary"] > best_primary:
                best_primary, best = m["primary"], (m["GAUC"], m["nDCG@5"], m["primary"])
        primaries.append(best[2]); gaucs.append(best[0]); ndcgs.append(best[1])
        del model
        keras.backend.clear_session()
    summarize_and_save(
        "Deep MLP (TensorFlow/Keras, emb=32, [256,128,64], 6 epochs) — cross-check",
        primaries, gaucs, ndcgs, time.time() - t0,
        note="cross-checks run_deep_mlp.py's PyTorch result with a different framework, same architecture",
    )


if __name__ == "__main__":
    main()
