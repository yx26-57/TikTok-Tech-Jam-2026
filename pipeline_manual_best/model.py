"""Model definitions.

FM is the official baseline model (copied verbatim from the starter kit).
The agent adds/edits model classes here for architecture and loss changes.

Contract: every class registered in MODEL_REGISTRY must implement
    step(X, y) -> float loss           # one gradient step on a batch
    predict(X, bs=200_000) -> ndarray  # scores for a batch of rows
    state() / load_state(state)        # for checkpointing the best epoch
so pipeline/train.py's generic training loop works unmodified for any
pointwise model. A genuinely different training paradigm (pairwise/
listwise loss, which needs per-user grouped batches rather than i.i.d.
rows) will also need train.py's loop edited — that's expected and fine,
train.py is agent-editable too.
"""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class FM:
    """Factorization Machine — official baseline. k=16, lr=0.001, Adam,
    pointwise logloss. dim = total vocab size across all fields (from
    pipeline/data.py's encode())."""

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0):
        rng = np.random.default_rng(seed)
        self.V = rng.normal(0, 0.01, (dim, k)).astype(np.float32)
        self.W = np.zeros(dim, dtype=np.float32)
        self.b = np.float32(0.0)
        self.lr, self.l2 = lr, l2
        self.mV = np.zeros_like(self.V); self.vV = np.zeros_like(self.V)
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.t = 0

    def logits(self, X):
        E = self.V[X]                                   # (B,F,k)
        S = E.sum(1)                                     # (B,k)
        inter = 0.5 * ((S ** 2).sum(1) - (E ** 2).sum((1, 2)))
        return self.b + self.W[X].sum(1) + inter, E, S

    def step(self, X, y):
        B = len(y)
        z, E, S = self.logits(X)
        g = ((sigmoid(z) - y) / B).astype(np.float32)
        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, g[:, None])
        np.add.at(gV, X, g[:, None, None] * (S[:, None, :] - E))
        self._adam_update(gV, gW, bias_grad=g.sum())
        return float(-np.mean(y * np.log(sigmoid(z) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z) + 1e-9)))

    def step_bpr(self, Xpos, Xneg):
        """One pairwise (BPR) gradient step: for each row i, Xpos[i] and
        Xneg[i] are a positive and a negative impression sampled from the
        SAME user, and the loss is -log(sigmoid(score(pos) - score(neg))).
        This directly targets within-user ranking, which is what GAUC and
        nDCG@5 actually measure — unlike step()'s pointwise logloss, which
        only targets calibrated per-row probability.

        Derivation: let s = sigmoid(z_pos - z_neg), loss = -log(s).
        d(loss)/d(z_pos) = s - 1, d(loss)/d(z_neg) = 1 - s (equal and
        opposite, so the bias term b cancels exactly in the pairwise
        difference and gets no gradient here — expected, not a bug).
        Everything else reuses the same per-row gradient shape as step().
        """
        B = len(Xpos)
        zp, Ep, Sp = self.logits(Xpos)
        zn, En, Sn = self.logits(Xneg)
        s = sigmoid(zp - zn)
        coefp = ((s - 1) / B).astype(np.float32)
        coefn = ((1 - s) / B).astype(np.float32)
        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, Xpos, coefp[:, None])
        np.add.at(gW, Xneg, coefn[:, None])
        np.add.at(gV, Xpos, coefp[:, None, None] * (Sp[:, None, :] - Ep))
        np.add.at(gV, Xneg, coefn[:, None, None] * (Sn[:, None, :] - En))
        self._adam_update(gV, gW, bias_grad=0.0)  # bias cancels in the pairwise difference
        return float(-np.mean(np.log(s + 1e-9)))

    def _adam_update(self, gV, gW, bias_grad):
        gV = gV + self.l2 * self.V; gW = gW + self.l2 * self.W
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for P, G, M, Vv in ((self.V, gV, self.mV, self.vV), (self.W, gW, self.mW, self.vW)):
            M *= b1; M += (1 - b1) * G
            Vv *= b2; Vv += (1 - b2) * (G * G)
            P -= self.lr * (M / (1 - b1 ** self.t)) / (np.sqrt(Vv / (1 - b2 ** self.t)) + eps)
        self.b -= self.lr * bias_grad

    def step_listwise(self, X, y, group_id, n_groups):
        """One listwise (softmax cross-entropy, ListNet-style) gradient step.
        Rows are grouped by user (group_id in [0, n_groups)); every group here
        is guaranteed >=1 positive (caller filters, since a group with none
        has no target to normalize against). Target per row: t_i = y_i /
        n_pos_g (uniform over that group's positives, 0 for negatives) —
        this is a soft multi-label distribution over "which item in this
        user's batch-sample is the relevant one", which is what nDCG/GAUC
        actually reward getting right, unlike step()'s per-row pointwise
        logloss which never looks at other rows in the same user.

        Standard softmax-CE gradient: d(loss)/d(z_i) = softmax_i - t_i.
        Scaled by 1/n_groups (not 1/n_rows) so a user with many sampled
        rows doesn't dominate the batch gradient more than a user with few
        — every user's ranking mistake counts equally, same spirit as
        GAUC/nDCG's per-user (not per-row) evaluation.
        """
        z, E, S = self.logits(X)
        gmax = np.full(n_groups, -np.inf, dtype=np.float32)
        np.maximum.at(gmax, group_id, z)
        expz = np.exp((z - gmax[group_id]).astype(np.float32))
        denom = np.zeros(n_groups, dtype=np.float32)
        np.add.at(denom, group_id, expz)
        softmax = expz / (denom[group_id] + 1e-9)
        npos = np.zeros(n_groups, dtype=np.float32)
        np.add.at(npos, group_id, y)
        target = y / (npos[group_id] + 1e-9)
        coef = ((softmax - target) / n_groups).astype(np.float32)
        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, coef[:, None])
        np.add.at(gV, X, coef[:, None, None] * (S[:, None, :] - E))
        self._adam_update(gV, gW, bias_grad=coef.sum())
        ce = -np.sum(target * np.log(softmax + 1e-9)) / n_groups
        return float(ce)

    def predict(self, X, bs=200_000):
        return np.concatenate([self.logits(X[i:i + bs])[0] for i in range(0, len(X), bs)])

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b))

    def load_state(self, state):
        self.V, self.W, self.b = state


class FMMultiTask(FM):
    """Hard-shared-embedding multi-task FM: one shared V (and its FM
    interaction term, inherited from FM) feeds two linear heads — the
    main task (long_view, self.W/self.b — same as plain FM) and an
    auxiliary task (is_click, self.Wa/self.ba). is_click is denser than
    long_view in this data (~45% positive vs ~33%), so the hypothesis is
    that training the shared embeddings against that denser signal too
    gives better-regularized user/video representations for the sparser
    main task, at inference the model IS just plain FM (predict/logits/
    state/load_state are all inherited unmodified and only ever look at
    V/W/b — the aux head only influences training, never scoring).

    total_loss = main_loss + aux_weight * aux_loss. V's gradient is the
    sum of both tasks' contributions (since the interaction term is
    shared); W_main/b_main and W_aux/b_aux each get their own gradient
    and their own Adam moments (aux head keeps a separate step counter
    from the main head/V's, which is fine — Adam's bias correction is
    per parameter group, not globally synchronized).
    """

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0, aux_weight=0.3):
        super().__init__(dim, k=k, lr=lr, l2=l2, seed=seed)
        self.Wa = np.zeros(dim, dtype=np.float32)
        self.ba = np.float32(0.0)
        self.mWa = np.zeros_like(self.Wa); self.vWa = np.zeros_like(self.Wa)
        self.t_aux = 0
        self.aux_weight = aux_weight

    def step_multitask(self, X, y_main, y_aux):
        B = len(y_main)
        E = self.V[X]; S = E.sum(1)
        inter = 0.5 * ((S ** 2).sum(1) - (E ** 2).sum((1, 2)))
        z_main = self.b + self.W[X].sum(1) + inter
        z_aux = self.ba + self.Wa[X].sum(1) + inter
        g_main = ((sigmoid(z_main) - y_main) / B).astype(np.float32)
        g_aux = (((sigmoid(z_aux) - y_aux) / B) * self.aux_weight).astype(np.float32)

        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W); gWa = np.zeros_like(self.Wa)
        np.add.at(gW, X, g_main[:, None])
        np.add.at(gWa, X, g_aux[:, None])
        np.add.at(gV, X, g_main[:, None, None] * (S[:, None, :] - E))
        np.add.at(gV, X, g_aux[:, None, None] * (S[:, None, :] - E))  # V gets both tasks' signal

        self._adam_update(gV, gW, bias_grad=g_main.sum())  # updates V (shared) + W/b (main head)

        gWa = gWa + self.l2 * self.Wa
        self.t_aux += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.mWa *= b1; self.mWa += (1 - b1) * gWa
        self.vWa *= b2; self.vWa += (1 - b2) * (gWa * gWa)
        self.Wa -= self.lr * (self.mWa / (1 - b1 ** self.t_aux)) / (np.sqrt(self.vWa / (1 - b2 ** self.t_aux)) + eps)
        self.ba -= self.lr * g_aux.sum()

        return float(-np.mean(y_main * np.log(sigmoid(z_main) + 1e-9)
                               + (1 - y_main) * np.log(1 - sigmoid(z_main) + 1e-9)))


def _attention(V, X, hist_table, pad_id):
    """Shared forward half of the target-attention mechanism (used by both
    FMAttn and FMAttnMTL below, so the math has exactly one implementation).
    Returns everything the matching _attention_grad() call needs."""
    hist_ids = hist_table[X[:, 0]]                          # (B,H)
    mask = hist_ids != pad_id                                 # (B,H)
    e = V[X[:, 2]]                                            # (B,k) candidate author
    Hh = V[hist_ids]                                          # (B,H,k)
    s = np.einsum('bk,bhk->bh', e, Hh).astype(np.float32)
    s = np.where(mask, s, -1e9).astype(np.float32)
    smax = s.max(1, keepdims=True)
    exps = np.exp(s - smax) * mask
    alpha = (exps / (exps.sum(1, keepdims=True) + 1e-9)).astype(np.float32)
    s_clean = np.where(mask, s, 0.0).astype(np.float32)
    extra = np.einsum('bh,bh->b', alpha, s_clean).astype(np.float32)
    return extra, e, Hh, alpha, s_clean, hist_ids


def _attention_grad(V, X, e, Hh, alpha, s_clean, extra, hist_ids, g):
    """gV contribution (same shape as V) for the attention term, given
    g = dL/d(extra) per row (same scalar as dL/d(z_main), since z_main =
    z_fm + extra — see FMAttn's docstring for the derivation of d(extra)/de
    and d(extra)/dh_j)."""
    u = np.einsum('bh,bhk->bk', alpha, Hh)
    w = np.einsum('bh,bhk->bk', alpha * s_clean, Hh)
    de = u * (1.0 - extra)[:, None] + w
    gV = np.zeros_like(V)
    np.add.at(gV, X[:, 2], g[:, None] * de)
    coeff = alpha * (s_clean - extra[:, None] + 1.0)          # 0 wherever alpha is 0 (padding)
    dh = coeff[:, :, None] * e[:, None, :]
    np.add.at(gV, hist_ids.reshape(-1), (g[:, None, None] * dh).reshape(-1, V.shape[1]))
    return gV


class FMAttn(FM):
    """FM + target-attention over the user's recent author-id history —
    organizer's #2-ranked unexplored direction ("用户历史序列...DIN/SIM 那
    一类的兴趣建模是完全空白的方向"), scoped down to something numpy-only
    and verifiable in a hackathon timebox rather than a full DIN/SIM stack.

    Candidate author embedding e = V[author_id] attends over the row's
    user's history embeddings H_j = V[hist_author_id_j] (self.hist_table,
    built once from train data by train.py's build_history_table — a
    (dim+1, hist_len) lookup array indexed directly by encoded user_id,
    padded with self.pad_id = the original dim, a reserved always-zero row
    appended to V/W by using dim+1 as the constructor's dim).

    extra = sum_j alpha_j * s_j, where s_j = e . H_j (attention score) and
    alpha = softmax(s) over the user's real (non-pad) history entries. This
    is algebraically the softmax-weighted average of the candidate's
    similarity to each history item — i.e. "how much does this candidate
    look like something this user already engaged with", using the SAME
    embedding table as key/value/query (DIN-style embedding sharing) rather
    than a separate value transform. z_total = z_fm + extra; step() and
    predict() are both overridden (not just one) since the forward pass
    changed and the inherited step()'s gradient would otherwise silently
    stop matching what predict() actually scores.

    KNOWN SIMPLIFICATION (documented, not hidden): self.hist_table is built
    from ALL of a user's train rows with no causal/leave-one-out masking,
    so a train row's own author can appear in its own attention history.
    This is harmless for what's actually graded (valid/test rows only see
    TRAIN history, which strictly precedes them in time — no leakage into
    the reported metric), but may make TRAIN-row gradients mildly
    optimistic. Flagged rather than fixed given the time cost of building
    a proper per-row leave-one-out index.
    """

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0, hist_len=20):
        self.pad_id = dim
        super().__init__(dim + 1, k=k, lr=lr, l2=l2, seed=seed)
        self.hist_len = hist_len
        self.hist_table = np.full((dim + 1, hist_len), dim, dtype=np.int64)

    def set_history(self, hist_table):
        self.hist_table = hist_table

    def _attn(self, X):
        return _attention(self.V, X, self.hist_table, self.pad_id)

    def step(self, X, y):
        B = len(y)
        z_fm, E, S = self.logits(X)
        extra, e, Hh, alpha, s_clean, hist_ids = self._attn(X)
        z = z_fm + extra
        g = ((sigmoid(z) - y) / B).astype(np.float32)

        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, g[:, None])
        np.add.at(gV, X, g[:, None, None] * (S[:, None, :] - E))   # base FM part (all 5 fields, inc. author)
        gV += _attention_grad(self.V, X, e, Hh, alpha, s_clean, extra, hist_ids, g)

        self._adam_update(gV, gW, bias_grad=g.sum())
        return float(-np.mean(y * np.log(sigmoid(z) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z) + 1e-9)))

    def predict(self, X, bs=200_000):
        out = []
        for i in range(0, len(X), bs):
            Xb = X[i:i + bs]
            z_fm, _, _ = self.logits(Xb)
            extra, *_ = self._attn(Xb)
            out.append(z_fm + extra)
        return np.concatenate(out)


class FMAttnMTL(FM):
    """FMAttn + FMMultiTask combined: both individually beat the pointwise
    FM baseline (iteration 3: multi-task 0.6018; iteration 6: attention
    0.6017) but neither beat the OTHER's gain, so this iteration tests
    whether their gains are complementary (different mechanisms — denser
    aux-signal regularization of V vs. a candidate-dependent history
    interaction term — plausibly additive) rather than redundant.

    Shared V/dim+1-padding/hist_table from FMAttn; shared Wa/ba/aux_weight
    aux head from FMMultiTask. The attention extra term is added to the
    MAIN task logits only (z_main = z_fm_main + extra); the aux (is_click)
    head stays plain pointwise on the shared V, unchanged from FMMultiTask
    — one new mechanism (attention) layered on the previously-validated
    one (multi-task), not two new mechanisms at once, consistent with this
    run's "one hypothesis per iteration" discipline even though the
    hypothesis itself is a combination of two earlier ones.
    """

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0, hist_len=20, aux_weight=0.3):
        self.pad_id = dim
        super().__init__(dim + 1, k=k, lr=lr, l2=l2, seed=seed)
        self.hist_len = hist_len
        self.hist_table = np.full((dim + 1, hist_len), dim, dtype=np.int64)
        self.Wa = np.zeros(dim + 1, dtype=np.float32)
        self.ba = np.float32(0.0)
        self.mWa = np.zeros_like(self.Wa); self.vWa = np.zeros_like(self.Wa)
        self.t_aux = 0
        self.aux_weight = aux_weight

    def set_history(self, hist_table):
        self.hist_table = hist_table

    def _attn(self, X):
        return _attention(self.V, X, self.hist_table, self.pad_id)

    def step_attn_multitask(self, X, y_main, y_aux):
        B = len(y_main)
        E = self.V[X]; S = E.sum(1)
        inter = 0.5 * ((S ** 2).sum(1) - (E ** 2).sum((1, 2)))
        z_main_fm = self.b + self.W[X].sum(1) + inter
        z_aux = self.ba + self.Wa[X].sum(1) + inter
        extra, e, Hh, alpha, s_clean, hist_ids = self._attn(X)
        z_main = z_main_fm + extra

        g_main = ((sigmoid(z_main) - y_main) / B).astype(np.float32)
        g_aux = (((sigmoid(z_aux) - y_aux) / B) * self.aux_weight).astype(np.float32)

        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W); gWa = np.zeros_like(self.Wa)
        np.add.at(gW, X, g_main[:, None])
        np.add.at(gWa, X, g_aux[:, None])
        np.add.at(gV, X, g_main[:, None, None] * (S[:, None, :] - E))
        np.add.at(gV, X, g_aux[:, None, None] * (S[:, None, :] - E))
        gV += _attention_grad(self.V, X, e, Hh, alpha, s_clean, extra, hist_ids, g_main)

        self._adam_update(gV, gW, bias_grad=g_main.sum())

        gWa = gWa + self.l2 * self.Wa
        self.t_aux += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.mWa *= b1; self.mWa += (1 - b1) * gWa
        self.vWa *= b2; self.vWa += (1 - b2) * (gWa * gWa)
        self.Wa -= self.lr * (self.mWa / (1 - b1 ** self.t_aux)) / (np.sqrt(self.vWa / (1 - b2 ** self.t_aux)) + eps)
        self.ba -= self.lr * g_aux.sum()

        return float(-np.mean(y_main * np.log(sigmoid(z_main) + 1e-9)
                               + (1 - y_main) * np.log(1 - sigmoid(z_main) + 1e-9)))

    def predict(self, X, bs=200_000):
        out = []
        for i in range(0, len(X), bs):
            Xb = X[i:i + bs]
            z_fm, _, _ = self.logits(Xb)
            extra, *_ = self._attn(Xb)
            out.append(z_fm + extra)
        return np.concatenate(out)


class FMDeepFM(FM):
    """FM + a small nonlinear interaction head (organizer's #5-ranked
    direction, DeepFM-style), scoped down to what's tractable to hand-roll
    and gradient-check in numpy. Deliberately tried AFTER multitask/
    attention (iterations 3,6,7) turned out to be noise-level (iteration
    8): the organizer's own capacity sweep (embedding dim k=8/16/32, all
    ~flat) already ruled out MORE of the SAME (bilinear FM) capacity, but
    never tested a genuinely nonlinear combination of the field
    embeddings — that's a qualitatively different lever, not just a bigger
    version of the one already ruled out, so it's still worth a real test
    despite the organizer's low prioritization of "#5 model change" (which
    was reasoning about that capacity result, not about nonlinearity).

    concat = V[X].reshape(B, n_fields*k) (the same 5 field embeddings FM's
    bilinear term already uses, just concatenated instead of pairwise-
    interacted) -> Dense(hidden, relu) -> Dense(1) -> z_dnn, added on top
    of the base FM logits: z_total = z_fm + z_dnn. Both step() and
    predict() overridden (same reason as FMAttn: the forward pass changed,
    so the inherited gradient/predict would silently mismatch otherwise).
    DNN weights get their own Adam moments/step counter (t_dnn), same
    pattern as FMMultiTask's aux head.
    """

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0, n_fields=5, hidden=32):
        super().__init__(dim, k=k, lr=lr, l2=l2, seed=seed)
        self.n_fields, self.hidden = n_fields, hidden
        rng2 = np.random.default_rng(seed + 1000)
        in_dim = n_fields * k
        self.W1 = (rng2.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng2.standard_normal((hidden, 1)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.float32(0.0)
        self.mW1 = np.zeros_like(self.W1); self.vW1 = np.zeros_like(self.W1)
        self.mb1 = np.zeros_like(self.b1); self.vb1 = np.zeros_like(self.b1)
        self.mW2 = np.zeros_like(self.W2); self.vW2 = np.zeros_like(self.W2)
        self.mb2 = np.float32(0.0); self.vb2 = np.float32(0.0)
        self.t_dnn = 0

    def _dnn_forward(self, E):
        B = E.shape[0]
        concat = E.reshape(B, -1)
        pre1 = concat @ self.W1 + self.b1
        Z1 = np.maximum(pre1, 0.0)
        z_dnn = (Z1 @ self.W2).ravel() + self.b2
        return z_dnn, concat, pre1, Z1

    def step(self, X, y):
        B = len(y)
        z_fm, E, S = self.logits(X)
        z_dnn, concat, pre1, Z1 = self._dnn_forward(E)
        z = z_fm + z_dnn
        g = ((sigmoid(z) - y) / B).astype(np.float32)

        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W)
        np.add.at(gW, X, g[:, None])
        np.add.at(gV, X, g[:, None, None] * (S[:, None, :] - E))   # base FM part

        gW2 = (Z1.T @ g[:, None]).astype(np.float32)
        gb2 = np.float32(g.sum())
        dZ1 = g[:, None] * self.W2.reshape(1, -1)
        dpre1 = (dZ1 * (pre1 > 0)).astype(np.float32)
        gW1 = (concat.T @ dpre1).astype(np.float32)
        gb1 = dpre1.sum(0).astype(np.float32)
        dconcat = dpre1 @ self.W1.T
        dE = dconcat.reshape(B, self.n_fields, self.V.shape[1]).astype(np.float32)
        np.add.at(gV, X, dE)                                        # DNN's contribution, same V positions

        self._adam_update(gV, gW, bias_grad=g.sum())

        gW1 = gW1 + self.l2 * self.W1
        gW2 = gW2 + self.l2 * self.W2
        self.t_dnn += 1
        b1c, b2c, eps = 0.9, 0.999, 1e-8
        bc1 = 1 - b1c ** self.t_dnn; bc2 = 1 - b2c ** self.t_dnn
        for P, G, M, Vv in ((self.W1, gW1, self.mW1, self.vW1), (self.b1, gb1, self.mb1, self.vb1),
                            (self.W2, gW2, self.mW2, self.vW2)):
            M *= b1c; M += (1 - b1c) * G
            Vv *= b2c; Vv += (1 - b2c) * (G * G)
            P -= self.lr * (M / bc1) / (np.sqrt(Vv / bc2) + eps)
        self.mb2 = b1c * self.mb2 + (1 - b1c) * gb2
        self.vb2 = b2c * self.vb2 + (1 - b2c) * (gb2 * gb2)
        self.b2 -= self.lr * (self.mb2 / bc1) / (np.sqrt(self.vb2 / bc2) + eps)

        return float(-np.mean(y * np.log(sigmoid(z) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z) + 1e-9)))

    def predict(self, X, bs=200_000):
        out = []
        for i in range(0, len(X), bs):
            Xb = X[i:i + bs]
            z_fm, E, _ = self.logits(Xb)
            z_dnn, *_ = self._dnn_forward(E)
            out.append(z_fm + z_dnn)
        return np.concatenate(out)

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b),
                self.W1.copy(), self.b1.copy(), self.W2.copy(), np.float32(self.b2))

    def load_state(self, state):
        self.V, self.W, self.b, self.W1, self.b1, self.W2, self.b2 = state


class FMDeepMTL(FM):
    """FMDeepFM + FMMultiTask combined: the DNN head (validated, robust,
    iteration 10: +0.00275 over baseline, 8x seed std) plus the is_click
    auxiliary head (iteration 3: not robust alone, iteration 8) -- tried
    because the DNN head changes the FUNCTIONAL FORM of the interaction
    (a different lever than the additive-signal changes that failed to
    clear noise), so it's not certain the aux head's earlier null result
    generalizes to this different base model. Multi-seed evaluated from
    the start either way, per iteration 8/10's established discipline.

    DNN's z_dnn is added to the main task only, same as FMDeepFM; aux head
    (Wa/ba) stays plain pointwise on shared V, same as FMMultiTask/
    FMAttnMTL. Three gradient sources accumulate into gV: main-task base
    FM, aux-task base FM, and the DNN term (driven by the main task's
    per-row coefficient only) -- same accumulation pattern already used
    (and gradient-verified) in FMAttnMTL, with the DNN term substituted
    for the attention term (DNN's own backward was independently verified
    in FMDeepFM).
    """

    def __init__(self, dim, k=16, lr=0.001, l2=1e-6, seed=0, n_fields=5, hidden=32, aux_weight=0.3):
        super().__init__(dim, k=k, lr=lr, l2=l2, seed=seed)
        self.n_fields, self.hidden = n_fields, hidden
        rng2 = np.random.default_rng(seed + 1000)
        in_dim = n_fields * k
        self.W1 = (rng2.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng2.standard_normal((hidden, 1)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.float32(0.0)
        self.mW1 = np.zeros_like(self.W1); self.vW1 = np.zeros_like(self.W1)
        self.mb1 = np.zeros_like(self.b1); self.vb1 = np.zeros_like(self.b1)
        self.mW2 = np.zeros_like(self.W2); self.vW2 = np.zeros_like(self.W2)
        self.mb2 = np.float32(0.0); self.vb2 = np.float32(0.0)
        self.t_dnn = 0
        self.Wa = np.zeros(dim, dtype=np.float32)
        self.ba = np.float32(0.0)
        self.mWa = np.zeros_like(self.Wa); self.vWa = np.zeros_like(self.Wa)
        self.t_aux = 0
        self.aux_weight = aux_weight

    def _dnn_forward(self, E):
        B = E.shape[0]
        concat = E.reshape(B, -1)
        pre1 = concat @ self.W1 + self.b1
        Z1 = np.maximum(pre1, 0.0)
        z_dnn = (Z1 @ self.W2).ravel() + self.b2
        return z_dnn, concat, pre1, Z1

    def step_deep_multitask(self, X, y_main, y_aux):
        B = len(y_main)
        E = self.V[X]; S = E.sum(1)
        inter = 0.5 * ((S ** 2).sum(1) - (E ** 2).sum((1, 2)))
        z_main_fm = self.b + self.W[X].sum(1) + inter
        z_aux = self.ba + self.Wa[X].sum(1) + inter
        z_dnn, concat, pre1, Z1 = self._dnn_forward(E)
        z_main = z_main_fm + z_dnn

        g_main = ((sigmoid(z_main) - y_main) / B).astype(np.float32)
        g_aux = (((sigmoid(z_aux) - y_aux) / B) * self.aux_weight).astype(np.float32)

        gV = np.zeros_like(self.V); gW = np.zeros_like(self.W); gWa = np.zeros_like(self.Wa)
        np.add.at(gW, X, g_main[:, None])
        np.add.at(gWa, X, g_aux[:, None])
        np.add.at(gV, X, g_main[:, None, None] * (S[:, None, :] - E))
        np.add.at(gV, X, g_aux[:, None, None] * (S[:, None, :] - E))

        gW2 = (Z1.T @ g_main[:, None]).astype(np.float32)
        dZ1 = g_main[:, None] * self.W2.reshape(1, -1)
        dpre1 = (dZ1 * (pre1 > 0)).astype(np.float32)
        gW1 = (concat.T @ dpre1).astype(np.float32)
        gb1 = dpre1.sum(0).astype(np.float32)
        dconcat = dpre1 @ self.W1.T
        dE = dconcat.reshape(B, self.n_fields, self.V.shape[1]).astype(np.float32)
        np.add.at(gV, X, dE)

        self._adam_update(gV, gW, bias_grad=g_main.sum())

        gW1 = gW1 + self.l2 * self.W1
        gW2 = gW2 + self.l2 * self.W2
        gb2 = np.float32(g_main.sum())
        self.t_dnn += 1
        b1c, b2c, eps = 0.9, 0.999, 1e-8
        bc1 = 1 - b1c ** self.t_dnn; bc2 = 1 - b2c ** self.t_dnn
        for P, G, M, Vv in ((self.W1, gW1, self.mW1, self.vW1), (self.b1, gb1, self.mb1, self.vb1),
                            (self.W2, gW2, self.mW2, self.vW2)):
            M *= b1c; M += (1 - b1c) * G
            Vv *= b2c; Vv += (1 - b2c) * (G * G)
            P -= self.lr * (M / bc1) / (np.sqrt(Vv / bc2) + eps)
        self.mb2 = b1c * self.mb2 + (1 - b1c) * gb2
        self.vb2 = b2c * self.vb2 + (1 - b2c) * (gb2 * gb2)
        self.b2 -= self.lr * (self.mb2 / bc1) / (np.sqrt(self.vb2 / bc2) + eps)

        gWa = gWa + self.l2 * self.Wa
        self.t_aux += 1
        ab1, ab2, aeps = 0.9, 0.999, 1e-8
        self.mWa *= ab1; self.mWa += (1 - ab1) * gWa
        self.vWa *= ab2; self.vWa += (1 - ab2) * (gWa * gWa)
        self.Wa -= self.lr * (self.mWa / (1 - ab1 ** self.t_aux)) / (np.sqrt(self.vWa / (1 - ab2 ** self.t_aux)) + aeps)
        self.ba -= self.lr * g_aux.sum()

        return float(-np.mean(y_main * np.log(sigmoid(z_main) + 1e-9)
                               + (1 - y_main) * np.log(1 - sigmoid(z_main) + 1e-9)))

    def predict(self, X, bs=200_000):
        out = []
        for i in range(0, len(X), bs):
            Xb = X[i:i + bs]
            z_fm, E, _ = self.logits(Xb)
            z_dnn, *_ = self._dnn_forward(E)
            out.append(z_fm + z_dnn)
        return np.concatenate(out)

    def state(self):
        return (self.V.copy(), self.W.copy(), np.float32(self.b),
                self.W1.copy(), self.b1.copy(), self.W2.copy(), np.float32(self.b2))

    def load_state(self, state):
        self.V, self.W, self.b, self.W1, self.b1, self.W2, self.b2 = state


MODEL_REGISTRY = {"fm": FM, "fm_mtl": FMMultiTask, "fm_attn": FMAttn, "fm_attn_mtl": FMAttnMTL,
                   "fm_deep": FMDeepFM, "fm_deep_mtl": FMDeepMTL}
