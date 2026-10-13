"""Task 15 — production-style recommender pipeline on MovieLens (retrieval -> scoring -> re-ranking).

  Context          data split, content features, popularity, release years
  two-tower        query tower (user ID + recent-genre mix) / candidate tower (item ID + genres), in-batch sampled-softmax with logQ correction
  Pipeline         ANN retrieval (FAISS) -> NeuMF scoring (Task 14) -> MMR/freshness/business-rule re-ranking, with per-stage timing
"""
import os, time, json
from dl_utils import *            # Data, ranks, hr_ndcg, summ, boot_ci, pair_boot_ci, get_baselines, ensure_pair_run, pair_scores, ART, ScoreKeeper ...
from dl_utils import _keras
import numpy as np, pandas as pd

D_EMB = 32


# ------------------------------------------------------------------ two-tower model
def build_towers(D, d=D_EMB, id_dim=32, hidden=64):
    tf, K = _keras(); L = K.layers
    u = K.Input((1,), name="user"); g = K.Input((D.n_genres,), name="gmix")
    x = L.Concatenate()([L.Flatten()(L.Embedding(D.n_users, id_dim, name="user_emb")(u)), g])
    q = L.Dense(d, name="q_out")(L.Dense(hidden, activation="relu", name="q_hidden")(x))
    qm = K.Model([u, g], q, name="query_tower")
    i = K.Input((1,), name="item")
    ge = L.Embedding(D.n_items, D.n_genres, weights=[D.G], trainable=False, name="item_genres")(i)
    y = L.Concatenate()([L.Flatten()(L.Embedding(D.n_items, id_dim, name="item_emb")(i)), L.Flatten()(ge)])
    c = L.Dense(d, name="c_out")(L.Dense(hidden, activation="relu", name="c_hidden")(y))
    cm = K.Model(i, c, name="candidate_tower")
    return qm, cm


def all_item_embeddings(cm, D):
    return cm.predict(np.arange(D.n_items).reshape(-1, 1), batch_size=4096, verbose=0).astype("float32")


def query_embeddings(qm, D, split="test"):
    inp = D.eval_inputs(split)
    return qm.predict([inp["u"].reshape(-1, 1), inp["gmix"]], batch_size=2048, verbose=0).astype("float32")


def train_two_tower(D, seed=0, epochs=40, patience=4, batch=1024, lr=2e-3, d=D_EMB, verbose=False, ex=None):
    """In-batch sampled softmax: the other items of the batch are the negatives; logits are corrected by -log(sampling prob) (Yi et al. 2019)
    so popular items, which appear in batches more often, are not unfairly penalised/boosted. Early stopping on validation NDCG@10 (full ranking)."""
    tf, K = _keras(); K.utils.set_random_seed(seed)
    qm, cm = build_towers(D, d); ex = ex or D.examples()
    U, I, GM = ex["u"].reshape(-1, 1).astype("int32"), ex["item"].astype("int32"), ex["gmix"]
    logq = tf.constant(np.log((D.item_count + 1.0) / (D.item_count + 1.0).sum()), tf.float32)
    opt = K.optimizers.Adam(lr); tv = qm.trainable_variables + cm.trainable_variables

    @tf.function
    def step(u, g, i):
        with tf.GradientTape() as tape:
            q = qm([u, g], training=True); c = cm(i[:, None], training=True)
            logits = tf.matmul(q, c, transpose_b=True) - tf.gather(logq, i)[None, :]
            same = tf.cast(tf.equal(i[:, None], i[None, :]), tf.float32) - tf.eye(tf.shape(i)[0])          # same item elsewhere in batch = not a negative
            logits = logits - 1e9 * same
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(tf.range(tf.shape(i)[0]), logits))
        opt.apply_gradients(zip(tape.gradient(loss, tv), tv)); return loss

    rng = np.random.default_rng(seed); best, bw, bad, hist = -1, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time(); p = rng.permutation(len(I)); ls = []
        for s in range(0, len(p) - batch + 1, batch):
            b = p[s:s + batch]; ls.append(float(step(U[b], GM[b], I[b])))
        S = query_embeddings(qm, D, "val") @ all_item_embeddings(cm, D).T
        nd = summ(ranks(S, D, "val"))["NDCG@10"]; hist.append({"epoch": ep, "loss": np.mean(ls), "val_NDCG@10": nd, "seconds": time.time() - t0})
        if verbose: print(f"  ep {ep:2d} loss {np.mean(ls):.4f} val NDCG@10 {nd:.4f}")
        if nd > best: best, bw, bad = nd, (qm.get_weights(), cm.get_weights()), 0
        else:
            bad += 1
            if bad >= patience: break
    qm.set_weights(bw[0]); cm.set_weights(bw[1])
    return qm, cm, pd.DataFrame(hist)


def load_two_tower(D, seed=0):
    qm, cm = build_towers(D); qm.load_weights(ART / f"twotower_q_s{seed}.weights.h5"); cm.load_weights(ART / f"twotower_c_s{seed}.weights.h5"); return qm, cm


def ensure_two_tower(D, seed=0, **kw):
    fq, fc, fh = ART / f"twotower_q_s{seed}.weights.h5", ART / f"twotower_c_s{seed}.weights.h5", ART / f"twotower_hist_s{seed}.csv"
    if fq.exists() and fc.exists() and fh.exists(): qm, cm = load_two_tower(D, seed); return qm, cm, pd.read_csv(fh)
    qm, cm, h = train_two_tower(D, seed=seed, **kw); qm.save_weights(fq); cm.save_weights(fc); h.to_csv(fh, index=False); return qm, cm, h


# ------------------------------------------------------------------ list-based evaluation
def list_metrics(lists, D, split="test", K=10):
    """lists: (n_users, N) item ids in rank order. Position of the held-out item (inf if not in list) -> per-user HR@K / NDCG@K."""
    target = D.val_item if split == "val" else D.test_item; lists = np.asarray(lists)
    hit = lists == target[:, None]; pos = np.where(hit.any(1), hit.argmax(1) + 1, np.inf)
    return hr_ndcg(pos, K)


def topk_from_scores(S, D, k=10, split="test"):
    seen = D.train_mat if split == "val" else D.trval_mat
    S2 = np.where(seen, -np.inf, np.asarray(S, np.float64) + 1e-6 * D.pop_norm); idx = np.argpartition(-S2, k, 1)[:, :k]
    return np.take_along_axis(idx, np.argsort(-np.take_along_axis(S2, idx, 1), 1), 1)


# ------------------------------------------------------------------ the production-style pipeline
class Pipeline:
    def __init__(self, D, qm, cm, neumf, index_kind="ivf", nlist=100, nprobe=10, seed_note=""):
        import faiss; self.faiss = faiss
        self.D, self.qm, self.cm, self.neumf = D, qm, cm, neumf
        self.item_emb = all_item_embeddings(cm, D); self.qemb_test = query_embeddings(qm, D, "test"); self.test_inp = D.eval_inputs("test")
        self.build_index(index_kind, nlist, nprobe)
        self.X = build_item_matrix(D.movies, tag_weight=0.0, year_mode="decade")           # Task 11 content features (genres + decade)
        self.year = D.movies.year.values.astype(float); self.G = D.G
        self.max_year = self.year.max(); self._stems()

    def build_index(self, kind="ivf", nlist=100, nprobe=10, M=32, ef_search=64, ef_construction=200, emb=None):
        f = self.faiss; E = self.item_emb if emb is None else emb; d = E.shape[1]
        if kind == "flat": idx = f.IndexFlatIP(d)
        elif kind == "ivf":
            idx = f.IndexIVFFlat(f.IndexFlatIP(d), d, nlist, f.METRIC_INNER_PRODUCT); idx.train(E); idx.nprobe = nprobe
        elif kind == "hnsw":
            idx = f.IndexHNSWFlat(d, M, f.METRIC_INNER_PRODUCT); idx.hnsw.efConstruction = ef_construction; idx.hnsw.efSearch = ef_search
        idx.add(E)
        if emb is None: self.index = idx
        return idx

    # ---- stage 1: retrieval (online query tower + ANN lookup)
    def query_embedding(self, u):
        return self.qm([self.test_inp["u"][u:u + 1].reshape(1, 1), self.test_inp["gmix"][u:u + 1]], training=False).numpy().astype("float32")

    def retrieve(self, u, k=100, q=None, index=None):
        """top-k UNSEEN items by inner product. Over-fetch (k + #seen items), drop seen ones; if an IVF index runs out of items, widen nprobe."""
        q = self.query_embedding(u) if q is None else q; seen = self.D.trval_mat[u]; idx = index or self.index
        kk = min(k + int(seen.sum()) + 20, self.D.n_items); npb0 = getattr(idx, "nprobe", None)
        try:
            while True:
                _, I = idx.search(q, kk); I = I[0]; I = I[(I >= 0) & ~seen[np.clip(I, 0, None)]]
                if len(I) >= k or npb0 is None or idx.nprobe >= idx.nlist: break
                idx.nprobe = min(idx.nprobe * 2, idx.nlist)
        finally:
            if npb0 is not None: idx.nprobe = npb0
        return I[:k]

    # ---- stage 2: scoring (NeuMF cross-feature model, Task 14)
    def score(self, u, cands):
        return self.neumf([np.full((len(cands), 1), u), np.asarray(cands).reshape(-1, 1)], training=False).numpy().ravel()

    # ---- stage 3: re-ranking
    def rerank(self, u, cands, scores, top_n=10, lam=1.0, fresh_w=0.0, fresh_half_life=10.0, tail_w=0.0, exclude=None):
        """business rule (drop already-seen / excluded) -> freshness bonus -> MMR diversity.  lam=1 -> pure relevance."""
        cands = np.asarray(cands); s = np.asarray(scores, float).copy(); keep = ~self.D.trval_mat[u][cands]
        if exclude is not None: keep &= ~np.isin(cands, exclude)
        cands, s = cands[keep], s[keep]
        rel = (s - s.min()) / (s.max() - s.min() + 1e-12)
        if fresh_w: rel = rel + fresh_w * np.exp(-(self.max_year - self.year[cands]) / fresh_half_life)
        if tail_w: rel = rel + tail_w * (1 - self.D.pop_norm[cands])
        if lam >= 1.0: o = np.argsort(-rel)[:top_n]; return cands[o]
        Xc = self.X[cands]; sim = np.asarray((Xc @ Xc.T).todense()); sel = [int(np.argmax(rel))]
        while len(sel) < min(top_n, len(cands)):
            mmr = lam * rel - (1 - lam) * sim[:, sel].max(1); mmr[sel] = -np.inf; sel.append(int(np.argmax(mmr)))
        return cands[sel]

    def get_recommendations(self, user_id, top_n=10, n_cand=100, lam=0.7, fresh_w=0.05, return_timing=False):
        """retrieve (query tower + ANN) -> score (NeuMF) -> re-rank (seen filter, freshness, MMR) -> franchise de-duplication."""
        t = [time.perf_counter()]
        q = self.query_embedding(user_id); t.append(time.perf_counter())
        cands = self.retrieve(user_id, n_cand, q=q); t.append(time.perf_counter())
        sc = self.score(user_id, cands); t.append(time.perf_counter())
        out = self.rerank(user_id, cands, sc, top_n + 15, lam=lam, fresh_w=fresh_w); out = self.dedupe_franchise(out, cands, sc, top_n); t.append(time.perf_counter())
        ms = {k: 1000 * (b - a) for k, a, b in zip(["query tower", "ANN retrieval", "scoring", "re-ranking"], t[:-1], t[1:])}
        return (out, ms) if return_timing else out

    def dedupe_franchise(self, lst, cands, scores, n=10):
        """business rule: at most one movie per title stem (sequels / series) in the final list."""
        stems = self._stems(); out, used = [], set()
        for i in lst:
            if stems[i] not in used: out.append(i); used.add(stems[i])
            if len(out) >= n: break
        for i in np.asarray(cands)[np.argsort(-np.asarray(scores))]:
            if len(out) >= n: break
            if i not in out and stems[i] not in used: out.append(i); used.add(stems[i])
        return np.array(out[:n])

    def _stems(self):
        if not hasattr(self, "_stem_cache"):
            import re
            def stem(t): t = re.sub(r"\s*\(\d{4}\)\s*$", "", t).lower(); t = re.split(r"[:\-–]", t)[0]; t = re.sub(r"(,? the)$", "", t.strip()); return re.sub(r"[\s]*(\d+|ii|iii|iv|v|vi)$", "", t).strip()
            self._stem_cache = np.array([stem(t) for t in self.D.titles])
        return self._stem_cache

    def titles(self, items): return [f"{self.D.titles[i]}" for i in items]


def get_pipeline(D, seed=0, **kw):
    qm, cm, _ = ensure_two_tower(D, seed)
    neumf = ensure_pair_run(D, "NeuMF", d=16, seed=0)[0]
    return Pipeline(D, qm, cm, neumf, **kw)
