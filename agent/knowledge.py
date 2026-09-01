"""Researcher / RAG node — retrieval over a curated knowledge base of
recommender-system techniques and this project's own measured findings.

DESIGN NOTE — why this makes NO LLM call. The obvious way to build a
"researcher" node is to ask the LLM to recall relevant papers. That would
be the third LLM request per iteration, and the binding constraint on
this whole project has been request count, not tokens: the Gemini free
tier allows 20 requests/day, and the graph already spends one on the
Planner, one on the Proposal, and one on the Reflector. A fourth would
cut the achievable iterations per day by 25% in exchange for information
the model largely already has in weights. So the Researcher is instead a
local, deterministic retriever over a hand-written corpus. That corpus is
worth more than recalled paper titles anyway, because it contains the
MEASURED results from this specific benchmark — including the negative
ones, which no paper will tell you.

Retrieval is TF-IDF cosine similarity (scikit-learn, already a
dependency) over the planner's stated direction. Deterministic, instant,
free, and reproducible across runs — which also means a replayed run
retrieves exactly the same documents, keeping the mock-provider harness
test meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class KnowledgeDoc:
    doc_id: str
    title: str
    body: str
    # 'measured' = an actual result on THIS benchmark; 'technique' = general
    # method description. Measured docs are ranked ahead of technique docs on
    # ties because a local measurement beats a general prior.
    kind: str = "technique"


# --- The corpus -----------------------------------------------------------
# Measured entries are transcribed from results/results_table.md and this
# project's run logs. Keep them factual: if a number changes, change it here.
KNOWLEDGE_BASE: list[KnowledgeDoc] = [
    KnowledgeDoc(
        "measured-deepfm", "DeepFM head is the one change that worked (+0.0028)",
        "A small 2-layer MLP over the concatenated field embeddings, added on top of FM's "
        "logits, moved multi-seed mean validation primary from 0.60144 to 0.60419 — about 8x "
        "the seed std, the largest validated gain found in this project. Robust across a "
        "hidden-size sweep (16/32/64 all within noise of each other). Mechanism: it changes "
        "the FUNCTIONAL FORM of the interaction (nonlinear) rather than adding capacity to "
        "FM's fixed bilinear form. deep MLP nonlinear interaction head DeepFM.", "measured"),
    KnowledgeDoc(
        "measured-dcn-variants", "DCN results depend heavily on what the cross layers consume",
        "A plain Deep & Cross Network over raw embeddings scored 0.60165 (barely above the "
        "0.60144 baseline). But a DCN-v2 whose cross layers operate on EXPLICIT PAIRWISE CROSS "
        "FEATURES (an xDeepFM-style intermediate step) reached 0.60422 — the best autonomous "
        "result. Lesson: 'use DCN' is underspecified; what the cross layers are fed matters "
        "more than the presence of cross layers. cross network deep and cross vector crossing.",
        "measured"),
    KnowledgeDoc(
        "measured-ranking-losses", "Pairwise and listwise ranking losses both underperform here",
        "BPR pairwise loss: multi-seed 0.5989 vs baseline 0.6014, a real ~0.0025 regression, "
        "confirmed across 3 seeds and 2 learning rates. Listwise per-user softmax / ListNet: "
        "best 0.5997 across a 4-point learning-rate sweep. Both are worse than plain pointwise "
        "logloss. The 'align the loss with the ranking metric' intuition did NOT pay off on this "
        "benchmark across two independent implementations. BPR listwise ListNet ranking loss "
        "pairwise softmax.", "measured"),
    KnowledgeDoc(
        "measured-aux-tasks", "Auxiliary engagement signals (is_click, is_like) add nothing",
        "Multi-task learning with is_click sharing embeddings looked positive on one seed "
        "(0.6018) but the 3-seed mean (0.60133) is BELOW baseline (0.60144) — noise. Adding the "
        "is_click head on top of the winning DeepFM base also gave no further gain (0.60438 vs "
        "0.60419, within noise). is_like is far sparser (1.8% positive vs is_click's 46%) and is "
        "expected to be worse. multi-task auxiliary head shared embeddings.", "measured"),
    KnowledgeDoc(
        "measured-trees", "Every tree-based model underperforms FM on this feature set",
        "LightGBM with native categorical splits: 0.60074. XGBoost native categorical: 0.59181. "
        "Random Forest (target-encoded): 0.59710. Decision Tree (target-encoded): 0.59176. All "
        "below the 0.60144 FM baseline, replicated across two independent GBDT implementations. "
        "High-cardinality id-like fields (user_id, video_id, author_id) favour dense low-rank "
        "embeddings over categorical leaf-splitting. gradient boosting trees LightGBM XGBoost "
        "random forest decision tree GBDT.", "measured"),
    KnowledgeDoc(
        "measured-capacity-and-features", "More features and more embedding capacity are both dead ends",
        "The organizers measured: adding all 13 CWM feature domains (vs the current 5) moved test "
        "primary 0.5950 -> 0.5940, slightly negative. Sweeping FM embedding dim k = 8/16/32 gave "
        "0.5895/0.5902/0.5887, essentially flat. Structural reason: a feature constant within a "
        "user contributes nothing to a WITHIN-USER ranking metric except through a cross term "
        "with an item-side feature. embedding dimension capacity more features feature engineering.",
        "measured"),
    KnowledgeDoc(
        "measured-plain-mlp", "A plain deep MLP loses to plain logistic regression here",
        "Deep MLP (embedding + [256,128,64], PyTorch) scored 0.60056; the identical architecture in "
        "TensorFlow scored 0.60077 (framework choice is irrelevant, 0.0002 apart). Plain logistic "
        "regression on one-hot features scored 0.60336 — better than every tree ensemble AND every "
        "plain MLP. Undirected nonlinearity loses to well-chosen explicit interaction structure. "
        "MLP multilayer perceptron deep network logistic regression linear.", "measured"),
    KnowledgeDoc(
        "measured-ceiling", "The realistic headroom is small — calibrate expectations",
        "Oracle ceiling on validation is 0.8484, but nDCG@5 is structurally capped because 27.1% of "
        "users are all-negative (nDCG@5=0 always) and 9.2% all-positive (=1 always). Across 12 "
        "models spanning numpy, sklearn, LightGBM, XGBoost, PyTorch and TensorFlow, the best "
        "achieved is 0.60422 vs a 0.60144 baseline. Realistic remaining headroom is on the order of "
        "0.003, not 0.10. Improvements of +0.001 are meaningful here; do not chase +0.05. ceiling "
        "headroom oracle expectations.", "measured"),
    KnowledgeDoc(
        "technique-causal-history", "Causal sequence modelling — the main genuinely untried direction",
        "Target-attention over user history (DIN-style: the candidate item's embedding attends over "
        "the user's recently-interacted items) was tried once here and came out noise-level (0.6017 "
        "vs 0.6015), BUT that implementation had a known bug: no causal / leave-one-out masking, so "
        "a training row's own item could appear in its own history, leaking the label. A properly "
        "causal version is UNTESTED and user history is the one substantial information source in "
        "this dataset that no model tried so far actually exploits. Techniques: DIN target attention, "
        "GRU4Rec recurrent session encoding, SASRec self-attention over the interaction sequence, "
        "mean-pooled history embedding as a simple baseline. Critical implementation requirement: "
        "build the history for a row using ONLY interactions strictly earlier in time than that row. "
        "sequence user history attention DIN SASRec GRU4Rec temporal causal masking.", "technique"),
    KnowledgeDoc(
        "technique-xdeepfm", "xDeepFM / Compressed Interaction Network",
        "xDeepFM adds a Compressed Interaction Network (CIN) that computes explicit vector-wise "
        "feature interactions at each layer via outer products between the current hidden state and "
        "the original embedding matrix, compressing with learned filters. Distinct from DCN's "
        "scalar-weighted crossing. Complements rather than replaces a plain deep MLP branch. "
        "xDeepFM CIN compressed interaction explicit vector-wise crossing.", "technique"),
    KnowledgeDoc(
        "technique-field-aware", "Field-aware and field-weighted factorization",
        "FFM gives each feature a separate latent vector per interacting FIELD, so user_id's "
        "interaction with video_id uses a different vector than with author_id. Costly in parameters "
        "(fields x dim). FwFM is the cheap middle ground: keep FM's single vector per feature but "
        "learn a scalar weight per field PAIR, which on a 5-field problem is only 10 extra "
        "parameters and directly tests whether some field pairs matter more than others. "
        "FFM FwFM field-aware field-weighted field pair interaction weights.", "technique"),
    KnowledgeDoc(
        "technique-regularization", "Regularisation and training-schedule levers",
        "When architecture search plateaus, the remaining levers are usually training-side: dropout "
        "on embeddings (not just hidden layers), embedding L2 / weight decay tuned separately from "
        "the MLP's, learning-rate warmup then cosine decay, label smoothing, larger batches with "
        "scaled learning rate, and longer training with stricter early-stopping patience. These are "
        "cheap to try relative to a new architecture and are frequently where real gains hide once "
        "the architecture is roughly right. dropout weight decay learning rate schedule warmup "
        "early stopping regularization hyperparameter tuning.", "technique"),
    KnowledgeDoc(
        "technique-ensembling", "Ensembling across seeds and across architectures",
        "Averaging predictions across seeds of one architecture is a free variance reduction and "
        "already beat every individual seed's test score in this project. The unexplored extension is "
        "ensembling across DISTINCT architectures (e.g. FM + DeepFM + DCN), which reduces correlated "
        "error rather than just seed noise and typically gains more than seed-averaging alone. "
        "Requires either rank-averaging or score standardisation before averaging, since different "
        "models produce differently-scaled logits. ensemble averaging blending seeds architectures "
        "rank averaging.", "technique"),
    KnowledgeDoc(
        "technique-embedding-init", "Embedding initialisation and rare-id handling",
        "High-cardinality id embeddings for rarely-seen ids are effectively noise at this data scale "
        "(1.14M rows). Options: frequency-based hashing of the long tail into shared buckets, a "
        "minimum-count threshold mapping rare ids to a single OOV embedding, initialising from a "
        "popularity prior rather than random, or explicitly adding a per-item bias term trained "
        "separately from the interaction vector. Directly targets the variance introduced by the tail. "
        "rare ids OOV hashing frequency threshold item bias popularity prior initialization.",
        "technique"),
]


class Researcher:
    """TF-IDF retriever over KNOWLEDGE_BASE. Falls back to keyword overlap
    if scikit-learn is unavailable, so the graph never hard-fails on a
    retrieval problem."""

    def __init__(self, docs: list[KnowledgeDoc] = None, include_architectures: bool = True):
        if docs is not None:
            self.docs = docs
        else:
            self.docs = list(KNOWLEDGE_BASE)
            if include_architectures:
                # The recommender-architecture catalog is retrievable too, so a
                # planner direction naming e.g. "NCF" or "DLRM" pulls that
                # architecture's implementation guidance into the Proposal
                # node's prompt. Imported lazily to keep the two modules
                # independently importable (model_zoo imports KnowledgeDoc
                # from here).
                try:
                    from model_zoo import as_knowledge_docs

                    self.docs.extend(as_knowledge_docs())
                except Exception:
                    pass
        self._vec = None
        self._matrix = None
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
            self._matrix = self._vec.fit_transform(
                [f"{d.title} {d.body}" for d in self.docs]
            )
        except Exception:
            self._vec = None  # keyword fallback below

    def retrieve(self, query: str, k: int = 3) -> list[KnowledgeDoc]:
        if not query or not query.strip():
            return self.docs[:k]
        if self._vec is not None:
            from sklearn.metrics.pairwise import cosine_similarity

            sims = cosine_similarity(self._vec.transform([query]), self._matrix)[0]
            # measured results outrank technique docs on near-ties
            bonus = {"measured": 0.02, "architecture": 0.01}
            scored = sorted(
                range(len(self.docs)),
                key=lambda i: sims[i] + bonus.get(self.docs[i].kind, 0.0),
                reverse=True,
            )
            return [self.docs[i] for i in scored[:k]]
        q = set(query.lower().split())
        scored = sorted(
            self.docs,
            key=lambda d: len(q & set(f"{d.title} {d.body}".lower().split())),
            reverse=True,
        )
        return scored[:k]

    @staticmethod
    def render(docs: list[KnowledgeDoc]) -> str:
        if not docs:
            return "(no relevant knowledge retrieved)"
        return "\n\n".join(
            f"[{d.doc_id}] ({d.kind}) {d.title}\n{d.body}" for d in docs
        )
