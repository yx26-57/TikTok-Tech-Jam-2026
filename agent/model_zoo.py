"""Candidate architecture catalog — the search space the agent works through.

WHY THIS EXISTS. Left to free association, the agent proposes whatever the
history most recently primed it with: across two real runs the linear agent
proposed DeepFM, then xDeepFM, then DCN, then a DCN variant — one narrow
lineage, never touching whole families of recommender architectures that
are standard on exactly this kind of problem (NCF, DLRM, AutoInt, FiBiNET,
two-tower). Nothing was steering coverage, so nothing covered.

This module makes the search space EXPLICIT and TRACKED. Each entry names
a real architecture, says what structural idea distinguishes it from what
is already tried, and carries enough implementation guidance to be written
against this pipeline's model interface in one file. `untried()` diffs the
catalog against experiment memory so the Planner is shown, every
iteration, exactly which families remain unexplored — turning "what should
I try?" from open-ended recall into systematic coverage of a known space.

Entries are deliberately annotated with a `prior` field — an honest
expectation given what this benchmark has already measured, not hype. An
architecture whose whole contribution is "a deeper MLP" should be marked
low here, because plain MLPs have already been measured to lose to
logistic regression on this feature set.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Architecture:
    key: str                 # MODEL_REGISTRY key the agent should register
    name: str
    family: str
    idea: str                # the ONE structural idea that distinguishes it
    implementation: str      # how to build it against this pipeline's interface
    prior: str               # honest expectation on THIS benchmark: high/medium/low
    why_prior: str
    aliases: list = field(default_factory=list)   # names that count as "tried"


# Ordered roughly by expected value on this specific benchmark, not by fame.
ARCHITECTURES: list[Architecture] = [
    Architecture(
        "fm_autoint", "AutoInt", "attention-based feature interaction",
        "Multi-head SELF-ATTENTION over the FIELD embeddings: treat the 5 field "
        "embeddings as a length-5 sequence and let each field attend to the others, "
        "so the model learns WHICH field pairs matter instead of weighting all "
        "pairs equally the way FM's bilinear term does.",
        "nn.MultiheadAttention(embed_dim=k, num_heads=2, batch_first=True) over the "
        "(B, F, k) embedding tensor, add a residual connection, flatten, then a "
        "linear head; sum with FM's logit. One model.py edit.",
        "high",
        "It is the cheapest untried way to make interaction weighting LEARNED rather "
        "than uniform. FM weights every field pair identically; the one change that "
        "worked here (DeepFM) worked by changing interaction FORM, and this changes "
        "it along a different axis than DCN's crossing did.",
        ["autoint", "self-attention", "attentional factorization"]),
    Architecture(
        "fm_dlrm", "DLRM (Meta)", "explicit dot-product interaction layer",
        "Facebook/Meta's production CTR architecture. Embeddings go through a "
        "'bottom MLP', then ALL PAIRWISE DOT PRODUCTS between field embeddings are "
        "computed explicitly and concatenated with the dense features, and that "
        "vector feeds a 'top MLP'. The dot-product interaction is explicit and "
        "second-order, unlike a plain MLP's implicit mixing.",
        "emb (B,F,k) -> Z = torch.bmm(emb, emb.transpose(1,2)) (B,F,F) -> take the "
        "upper triangle (F*(F-1)/2 = 10 values for 5 fields) -> concat with the "
        "flattened embeddings -> top MLP -> scalar. One model.py edit.",
        "high",
        "Directly generalises the mechanism behind this project's ONE win: the best "
        "autonomous result came from feeding explicit pairwise cross features into a "
        "deep head, which is precisely DLRM's interaction layer. It is the "
        "battle-tested version of the thing already shown to work here.",
        ["dlrm", "deep learning recommendation model"]),
    Architecture(
        "fm_ncf", "NCF / NeuMF", "learned (non-dot-product) user-item similarity",
        "Neural Collaborative Filtering replaces the inner product with a learned "
        "function: a Generalized Matrix Factorization branch (elementwise product of "
        "user and item embeddings) runs in parallel with an MLP branch over their "
        "concatenation, and the two are fused before the output layer (NeuMF).",
        "Two SEPARATE embedding tables for the user_id and video_id fields (NCF's "
        "point is that GMF and MLP branches do not share embeddings). GMF branch: "
        "u_gmf * v_gmf elementwise. MLP branch: MLP([u_mlp ; v_mlp]). Concat both, "
        "then a final linear layer. Other fields can be appended to the MLP branch. "
        "One model.py edit.",
        "medium",
        "NCF's canonical setting is pure user-item collaborative filtering, which is "
        "exactly this dataset's dominant signal (the organizers note user_id x "
        "video_id crossing captures most of the learnable signal). The caveat: NCF's "
        "MLP branch is the generic-nonlinearity kind that has underperformed here, so "
        "the GMF branch and the unshared embeddings are where the value would come from.",
        ["ncf", "neumf", "neural collaborative filtering", "gmf"]),
    Architecture(
        "fm_fibinet", "FiBiNET", "feature importance + bilinear interaction",
        "Two ideas: a SENET (squeeze-and-excitation) block that learns a per-FIELD "
        "importance weight and rescales each field's embedding, plus bilinear "
        "interaction (a learned matrix W between field pairs: u^T W v) instead of a "
        "plain dot product.",
        "SENET: mean-pool each field embedding to a scalar (B,F) -> small MLP "
        "F->F/2->F with sigmoid -> multiply back into the embeddings. Then bilinear "
        "pairwise terms with a shared or per-pair W. Sum with FM's logit. One "
        "model.py edit.",
        "high",
        "Field reweighting is a genuinely untried axis here and is cheap on 5 fields. "
        "Directly tests a hypothesis the organizers' own null results raise: if extra "
        "features did not help, maybe the existing fields are not equally useful and "
        "should be weighted rather than summed uniformly.",
        ["fibinet", "senet", "squeeze and excitation", "bilinear interaction"]),
    Architecture(
        "fm_din", "DIN / DIEN (causal)", "target attention over user history",
        "Deep Interest Network: the CANDIDATE item attends over the user's history of "
        "previously interacted items, producing a user representation that is specific "
        "to the item being scored, rather than one static user embedding.",
        "Build a per-user history array from the TRAIN split, strictly time-ordered. "
        "For each row, take the user's items STRICTLY EARLIER than that row, embed "
        "them, and attend with the candidate embedding as the query. Requires a "
        "data.py change to expose per-row history indices, then a model.py change — "
        "so plan it as two iterations, or precompute a fixed-length padded history "
        "column in data.py first.",
        "high",
        "User history is the single substantial information source in this dataset "
        "that NO model tried so far actually uses. The one previous attempt here was "
        "noise-level BUT had a known leakage bug (no leave-one-out masking), so the "
        "idea is UNTESTED rather than refuted. Highest-ceiling direction available.",
        ["din", "dien", "target attention", "user history", "sequence"]),
    Architecture(
        "fm_nfm", "NFM", "bi-interaction pooling before the MLP",
        "Neural Factorization Machines insert a 'bi-interaction pooling' layer — the "
        "sum of all pairwise elementwise PRODUCTS of field embeddings, giving a "
        "k-dimensional vector rather than FM's scalar — and feed THAT to the MLP, so "
        "the network starts from second-order information instead of raw embeddings.",
        "bi = 0.5 * ((sum_f e_f)^2 - sum_f e_f^2), shape (B,k) — note this is FM's "
        "interaction WITHOUT the final sum over k. Feed bi through dropout then the "
        "MLP. Small change to an existing DeepFM implementation. One model.py edit.",
        "high",
        "The most direct available test of the mechanism this project's best result "
        "suggests: that feeding the deep head second-order information beats feeding "
        "it raw embeddings. Cheap, and a clean ablation of the existing winner.",
        ["nfm", "bi-interaction", "neural factorization machine"]),
    Architecture(
        "fm_afm", "AFM", "attention-weighted pairwise interactions",
        "Attentional Factorization Machines keep FM's explicit pairwise products but "
        "learn an ATTENTION WEIGHT for each pair, so uninformative field pairs can be "
        "down-weighted instead of contributing equally to the sum.",
        "Compute all pairwise elementwise products e_i * e_j (10 pairs for 5 fields), "
        "shape (B,10,k); score each with a small attention MLP -> softmax over the 10 "
        "pairs -> weighted sum -> linear to scalar. Add to FM's linear term. One "
        "model.py edit.",
        "medium",
        "Same motivation as AutoInt but strictly more interpretable and cheaper on 5 "
        "fields; the attention weights themselves would be a diagnostic worth reading "
        "even if the score does not move.",
        ["afm", "attentional factorization machine"]),
    Architecture(
        "fm_twotower", "Two-Tower / DSSM", "separate user and item encoders",
        "A user tower encodes all user-side fields and an item tower encodes all "
        "item-side fields; the score is the dot product (or a small MLP) over the two "
        "tower outputs. Standard for retrieval, sometimes competitive for ranking.",
        "Split the 5 fields into user-side and item-side groups, run each group's "
        "concatenated embeddings through its own MLP to a shared dimension, then dot "
        "them. One model.py edit.",
        "low",
        "Two-tower's advantage is inference-time factorisation for retrieval, which "
        "this task does not need — impressions are already given and ranked WITHIN "
        "user. Worse, it forbids early user-item feature crossing, which is the exact "
        "signal the organizers identified as dominant. Included for coverage, and "
        "because measuring it would confirm the reasoning.",
        ["two-tower", "dssm", "twotower"]),
    Architecture(
        "fm_wide_deep", "Wide & Deep", "memorisation + generalisation",
        "A linear 'wide' term over raw/crossed features trained jointly with an "
        "embedding+MLP 'deep' tower; logits are summed.",
        "Wide: nn.Embedding(dim, 1) summed over fields. Deep: flattened embeddings "
        "through an MLP. Sum the two logits. One model.py edit.",
        "low",
        "ALREADY MEASURED here: 0.60111, below the 0.60144 baseline. Listed so the "
        "agent recognises it as tried rather than re-proposing it.",
        ["wide and deep", "wide&deep", "wide_deep"]),
    Architecture(
        "fm_deepfm", "DeepFM", "FM + parallel deep MLP",
        "An FM component and a deep MLP over the same embeddings, summed.",
        "Already implemented in this project.",
        "low",
        "ALREADY MEASURED and is the project's best hand-built result (0.60419). Do "
        "not re-propose as new; build on it instead.",
        ["deepfm", "fm_deep"]),
    Architecture(
        "fm_dcn_v2", "DCN / DCN-v2", "explicit bounded-degree crossing",
        "Cross layers computing x_{l+1} = x_0 * (W x_l + b) + x_l in parallel with a "
        "deep MLP.",
        "Already implemented in this project.",
        "low",
        "ALREADY MEASURED twice: 0.60165 over raw embeddings, 0.60422 when fed "
        "explicit pairwise cross features (the current best). Further plain-DCN "
        "variants are re-treading; vary what the cross layers CONSUME instead.",
        ["dcn", "deep and cross", "fm_dcn", "dcnv2"]),
    Architecture(
        "fm_xdeepfm", "xDeepFM / CIN", "compressed vector-wise interaction network",
        "A Compressed Interaction Network computing explicit vector-wise interactions "
        "via outer products at each layer.",
        "Already partially explored in this project.",
        "medium",
        "A scalar-dot-product approximation of this scored 0.60308 here; the TRUE CIN "
        "(outer products with learned compression filters) has not actually been "
        "built. A faithful implementation is a legitimate untried variant.",
        ["xdeepfm", "cin", "fm_xdeep", "compressed interaction"]),
]


def _norm(s: str) -> str:
    return (s or "").lower().replace("-", "_").replace(" ", "_")


def tried_keys(memory) -> set:
    """Which catalog entries experiment memory shows as already attempted.

    Matches on the MODEL_REGISTRY key AND on the architecture's aliases
    appearing in a hypothesis, because the agent frequently names an
    architecture in prose while registering it under a generic key."""
    seen = set()
    blobs = []
    for r in memory.records:
        if r.model:
            blobs.append(_norm(r.model))
        if r.hypothesis:
            blobs.append(_norm(r.hypothesis))
    blob = " ".join(blobs)
    for a in ARCHITECTURES:
        names = [a.key] + a.aliases
        if any(_norm(n) in blob for n in names):
            seen.add(a.key)
    return seen


def untried(memory) -> list[Architecture]:
    seen = tried_keys(memory)
    return [a for a in ARCHITECTURES if a.key not in seen]


def render_coverage(memory, max_entries: int = 6) -> str:
    """The coverage report shown to the Planner every iteration.

    Sorted so high-prior untried architectures come first — the point is to
    steer toward unexplored space with a real reason attached, not to dump
    a menu."""
    seen = tried_keys(memory)
    remaining = [a for a in ARCHITECTURES if a.key not in seen]
    order = {"high": 0, "medium": 1, "low": 2}
    remaining.sort(key=lambda a: order.get(a.prior, 3))
    done = [a.name for a in ARCHITECTURES if a.key in seen]

    lines = []
    if done:
        lines.append(f"ALREADY COVERED (do not re-propose as new): {', '.join(done)}")
    lines.append(f"\nNOT YET TRIED — {len(remaining)} recommender architectures remain in "
                 f"the catalog. Prefer these over inventing an unnamed variant, and "
                 f"prefer 'high' priors unless you have a specific reason:")
    for a in remaining[:max_entries]:
        lines.append(
            f"\n- {a.name}  [MODEL key: {a.key}]  (prior: {a.prior})\n"
            f"    idea: {a.idea}\n"
            f"    how:  {a.implementation}\n"
            f"    why:  {a.why_prior}"
        )
    if len(remaining) > max_entries:
        lines.append(f"\n(+{len(remaining)-max_entries} more in agent/model_zoo.py)")
    return "\n".join(lines)


def as_knowledge_docs():
    """Expose the catalog to the Researcher/RAG retriever so a planner
    direction naming an architecture retrieves its implementation guidance."""
    from knowledge import KnowledgeDoc

    return [
        KnowledgeDoc(
            f"arch-{a.key}", f"{a.name} ({a.family})",
            f"{a.idea} IMPLEMENTATION: {a.implementation} EXPECTATION ON THIS "
            f"BENCHMARK ({a.prior}): {a.why_prior} "
            f"Register it in MODEL_REGISTRY under the key '{a.key}'. "
            + " ".join(a.aliases),
            kind="architecture")
        for a in ARCHITECTURES
    ]
