"""
Task 14 helpers — deep-learning recommenders on MovieLens (implicit feedback, leave-one-out evaluation).

  Data               per-user chronological split: last interaction = TEST, second-last = VALIDATION, the rest = TRAIN
  ranks()/summ()     full-catalog ranking of the held-out item (HR@K, NDCG@K, MRR) + bootstrap CIs (Task 13's metrics, LOO form)
  sampled_ranks()    the NCF-paper protocol: rank the held-out item among 99 random negatives
  baselines          popularity, implicit ALS (Task 12 MF) and BPR (Task 12) re-tuned on this split
  NCF models         GMF, MLP, NeuMF (+ Wide & Deep) in Keras, negative-sampling trainer with early stopping
  softmax models     query tower psi(x) -> softmax over a catalog subset; full vs sampled-softmax training
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; os.environ["GLOG_minloglevel"] = "3"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # CPU-only: silence TensorFlow start-up noise
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, time, warnings
import numpy as np
import pandas as pd
from scipy import sparse

from recsys_utils import load_data, add_text_columns, build_item_matrix, ScoreKeeper, SCORE_DIR, BASE   # noqa: F401

ART = BASE / "artifacts"; ART.mkdir(exist_ok=True)
REF = BASE / "ref_scores"
HOUR_NAMES = ["night (0-5)", "morning (6-11)", "afternoon (12-17)", "evening (18-23)"]


def ref_metric(fname, key, default=None):
    try:
        return json.load(open(REF / fname))["metrics"].get(key, default)
    except Exception:
        return default


def load_metric(phase, key, default=None):
    try:
        return json.load(open(SCORE_DIR / f"phase{phase:02d}.json"))["metrics"].get(key, default)
    except Exception:
        return default


# ============================================================================= data
class Data:
    """Implicit feedback = every rating counts as an interaction ("the user chose to watch it")."""

    def __init__(self, hist_k=10, n_neg_eval=99, seed=7):
        movies, ratings, tags = load_data()
        self.movies = add_text_columns(movies, tags)
        self.titles = self.movies.title.values
        self.hist_k = hist_k
        r = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)
        self.users = np.sort(r.userId.unique())
        uix = pd.Series(np.arange(len(self.users)), index=self.users)
        mix = pd.Series(np.arange(len(self.movies)), index=self.movies.movieId.values)
        r["u"], r["i"] = uix[r.userId].values, mix[r.movieId].values
        r["from_end"] = r.groupby("u").cumcount(ascending=False)
        self.n_users, self.n_items = len(self.users), len(self.movies)
        self.all = r
        self.train, self.val, self.test = r[r.from_end >= 2], r[r.from_end == 1], r[r.from_end == 0]
        self.val_item = np.zeros(self.n_users, int); self.val_item[self.val.u.values] = self.val.i.values
        self.test_item = np.zeros(self.n_users, int); self.test_item[self.test.u.values] = self.test.i.values
        self.val_ts = np.zeros(self.n_users, np.int64); self.val_ts[self.val.u.values] = self.val.timestamp.values
        self.test_ts = np.zeros(self.n_users, np.int64); self.test_ts[self.test.u.values] = self.test.timestamp.values
        self.train_mat = np.zeros((self.n_users, self.n_items), bool); self.train_mat[self.train.u.values, self.train.i.values] = True
        self.trval_mat = self.train_mat.copy(); self.trval_mat[np.arange(self.n_users), self.val_item] = True
        self.all_mat = self.trval_mat.copy(); self.all_mat[np.arange(self.n_users), self.test_item] = True
        self.item_count = np.bincount(self.train.i.values, minlength=self.n_items).astype(float)
        self.pop_norm = np.log1p(self.item_count) / np.log1p(self.item_count.max())
        self.user_n = self.train.groupby("u").size().reindex(range(self.n_users)).values
        # genres
        gd = self.movies.genres.str.get_dummies("|").drop(columns=["(no genres listed)"], errors="ignore")
        self.genre_names = list(gd.columns); self.G = gd.values.astype(np.float32); self.n_genres = self.G.shape[1]
        # per-user chronological train sequences
        self.seq = [g.i.values for _, g in self.train.groupby("u")]
        self.seq_ts = [g.timestamp.values for _, g in self.train.groupby("u")]
        # fixed evaluation negatives (NCF protocol): 99 items the user never interacted with
        rng = np.random.default_rng(seed)
        self.neg = np.zeros((self.n_users, n_neg_eval), int)
        for u in range(self.n_users):
            cand = np.flatnonzero(~self.all_mat[u]); self.neg[u] = rng.choice(cand, n_neg_eval, replace=False)

    # ---- catalog subset (softmax models work over a tractable subset, ordered by popularity)
    def catalog(self, min_train=10):
        items = np.flatnonzero(self.item_count >= min_train)
        items = items[np.argsort(-self.item_count[items], kind="stable")]
        pos = -np.ones(self.n_items, int); pos[items] = np.arange(len(items))
        mask = np.zeros(self.n_items, bool); mask[items] = True
        return items, pos, mask

    # ---- (user, next item) training examples with optional history / context features
    def examples(self, cat_pos=None, k=None):
        k = k or self.hist_k
        U, I, H, GM, HR = [], [], [], [], []
        for u, (s, ts) in enumerate(zip(self.seq, self.seq_ts)):
            for t in range(len(s)):
                h = s[max(0, t - k):t]
                row = np.zeros(k, int); row[k - len(h):] = h + 1                 # left-padded, 0 = padding, items shifted by +1
                U.append(u); I.append(s[t]); H.append(row); HR.append(self.hour_bucket(ts[t]))
        U, I, H, HR = map(np.array, (U, I, H, HR))
        GM = self._gmix(H)
        out = {"u": U, "item": I, "hist": H, "gmix": GM, "hour": HR}
        if cat_pos is not None:
            keep = cat_pos[I] >= 0
            out = {kk: v[keep] for kk, v in out.items()}; out["y"] = cat_pos[out["item"]]
        return out

    def _gmix(self, H):
        Gp = np.vstack([np.zeros((1, self.n_genres), np.float32), self.G])      # row 0 = padding
        cnt = np.maximum((H > 0).sum(1, keepdims=True), 1)
        return (Gp[H].sum(1) / cnt).astype(np.float32)

    @staticmethod
    def hour_bucket(ts):
        return ((np.asarray(ts) // 3600) % 24) // 6                               # UTC hour -> 0 night, 1 morning, 2 afternoon, 3 evening

    def eval_inputs(self, split="test", k=None, hour=None):
        """Query features for every user at val/test time (history = most recent k items known at that time)."""
        k = k or self.hist_k
        H = np.zeros((self.n_users, k), int)
        for u in range(self.n_users):
            s = list(self.seq[u]) + ([self.val_item[u]] if split == "test" else [])
            h = np.array(s[-k:]); H[u, k - len(h):] = h + 1
        ts = self.val_ts if split == "val" else self.test_ts
        hb = self.hour_bucket(ts) if hour is None else np.full(self.n_users, hour)
        return {"u": np.arange(self.n_users), "hist": H, "gmix": self._gmix(H), "hour": hb}


# ============================================================================= metrics
def ranks(S, data, split="test", restrict=None):
    """Rank (1 = best) of each user's held-out item among ALL unseen items (train [+ val] items excluded). Misses -> n_items+1."""
    seen = data.train_mat if split == "val" else data.trval_mat
    target = data.val_item if split == "val" else data.test_item
    S2 = np.asarray(S, dtype=np.float64) + 1e-6 * data.pop_norm
    S2 = np.where(seen, -np.inf, S2)
    if restrict is not None:
        S2[:, ~restrict] = -np.inf
    ts = S2[np.arange(data.n_users), target]
    r = 1 + (S2 > ts[:, None]).sum(1)
    return np.where(np.isfinite(ts), r, data.n_items + 1)


def sampled_ranks(S, data, split="test"):
    """NCF protocol: rank of the held-out item among itself + 99 random never-seen items (ties count half)."""
    target = data.val_item if split == "val" else data.test_item
    st = S[np.arange(data.n_users), target]; sn = np.take_along_axis(np.asarray(S), data.neg, 1)
    return 1 + (sn > st[:, None]).sum(1) + 0.5 * (sn == st[:, None]).sum(1)


def hr_ndcg(r, K=10):
    r = np.asarray(r, float)
    return (r <= K).astype(float), np.where(r <= K, 1.0 / np.log2(r + 1), 0.0)


def summ(r, K=10):
    hr, nd = hr_ndcg(r, K)
    return {f"HR@{K}": hr.mean(), f"NDCG@{K}": nd.mean(), "MRR": (1.0 / np.asarray(r)).mean()}


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return tuple(np.percentile(m, [2.5, 97.5]))


def pair_boot_ci(a, b, B=2000, seed=0):
    return boot_ci(np.asarray(a, float) - np.asarray(b, float), B, seed)


def result_row(S, data, K=10, split="test", restrict=None):
    r_full = ranks(S, data, split, restrict)
    row = summ(r_full, K)
    if restrict is None:
        rs = sampled_ranks(S, data, split)
        h, n = hr_ndcg(rs, K); row.update({f"sampled HR@{K}": h.mean(), f"sampled NDCG@{K}": n.mean()})
    return row, r_full


# ============================================================================= baselines (Task 12 models re-tuned on this split)
def _conf(data, alpha=1.0, extra=None):
    d = data.train
    return sparse.csr_matrix((np.full(len(d), 1.0 + alpha), (d.u.values, d.i.values)), shape=(data.n_users, data.n_items))


def _np(a):
    return a.to_numpy() if hasattr(a, "to_numpy") else np.asarray(a)


def fit_als(data, factors, reg, alpha, iters=15, seed=0):
    from implicit.als import AlternatingLeastSquares
    m = AlternatingLeastSquares(factors=factors, regularization=reg, iterations=iters, random_state=seed)
    m.fit(_conf(data, alpha), show_progress=False)
    return _np(m.user_factors) @ _np(m.item_factors).T, m


def fit_bpr(data, factors, lr, reg, iters, seed=0):
    from implicit.bpr import BayesianPersonalizedRanking
    m = BayesianPersonalizedRanking(factors=factors, learning_rate=lr, regularization=reg, iterations=iters, random_state=seed)
    m.fit(_conf(data, 0.0), show_progress=False)
    return _np(m.user_factors) @ _np(m.item_factors).T, m


def get_baselines(data, force=False):
    """Popularity, ALS and BPR score matrices. The grid search (validation NDCG@10) runs once; its result is cached in artifacts/baselines.json."""
    cfgf = ART / "baselines.json"; out = {"Popularity": np.tile(data.pop_norm, (data.n_users, 1)), "Random": np.random.default_rng(0).random((data.n_users, data.n_items))}
    if cfgf.exists() and not force:
        cfg = json.load(open(cfgf))
    else:
        cfg, best = {}, (-1, None)
        for fa in (64, 128, 256):
            for reg in (10.0, 50.0, 150.0):
                for al in (1.0, 10.0, 40.0):
                    S, _ = fit_als(data, fa, reg, al); nd = summ(ranks(S, data, "val"))["NDCG@10"]
                    if nd > best[0]: best = (nd, dict(factors=fa, reg=reg, alpha=al))
        cfg["ALS"], cfg["ALS_val_NDCG@10"] = best[1], float(best[0]); best = (-1, None)
        for fa in (32, 64):
            for lr in (0.003, 0.01, 0.05):
                for it in (50, 100, 300):
                    S, _ = fit_bpr(data, fa, lr, 0.01, it); nd = summ(ranks(S, data, "val"))["NDCG@10"]
                    if nd > best[0]: best = (nd, dict(factors=fa, lr=lr, reg=0.01, iters=it))
        cfg["BPR"], cfg["BPR_val_NDCG@10"] = best[1], float(best[0])
        json.dump(cfg, open(cfgf, "w"), indent=1)
    out["Implicit ALS (Task 12 MF)"] = fit_als(data, **cfg["ALS"])[0]
    out["BPR (Task 12)"] = fit_bpr(data, **cfg["BPR"])[0]
    return out, cfg


# ============================================================================= NCF models (Keras)
def _keras():
    import tensorflow as tf, keras
    tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
    return tf, keras


def mlp_widths(d):
    return (4 * d, 2 * d, d)                     # d=16 -> 64 -> 32 -> 16 (the README's example)


def build_gmf(n_users, n_items, d=16, identity_ones=False):
    tf, K = _keras(); L = K.layers
    u, i = K.Input((1,), name="user"), K.Input((1,), name="item")
    p = L.Flatten()(L.Embedding(n_users, d, name="gmf_user_emb")(u)); q = L.Flatten()(L.Embedding(n_items, d, name="gmf_item_emb")(i))
    v = L.Multiply(name="gmf_vector")([p, q])
    if identity_ones:       # a_out = identity, h = 1  ->  exactly classic MF
        out = L.Dense(1, activation=None, use_bias=False, kernel_initializer="ones", trainable=False, name="gmf_out")(v)
    else:
        out = L.Dense(1, activation="sigmoid", name="gmf_out")(v)
    return K.Model([u, i], out, name="GMF")


def mlp_branch(u, i, n_users, n_items, d, L):
    p = L.Flatten()(L.Embedding(n_users, d, name="mlp_user_emb")(u)); q = L.Flatten()(L.Embedding(n_items, d, name="mlp_item_emb")(i))
    x = L.Concatenate(name="mlp_concat")([p, q])
    for j, w in enumerate(mlp_widths(d), 1):
        x = L.Dense(w, activation="relu", name=f"mlp_{j}")(x)
    return x


def build_mlp(n_users, n_items, d=16):
    tf, K = _keras(); L = K.layers
    u, i = K.Input((1,), name="user"), K.Input((1,), name="item")
    x = mlp_branch(u, i, n_users, n_items, d, L)
    return K.Model([u, i], L.Dense(1, activation="sigmoid", name="mlp_out")(x), name="MLP")


def build_neumf(n_users, n_items, d=16):
    tf, K = _keras(); L = K.layers
    u, i = K.Input((1,), name="user"), K.Input((1,), name="item")
    p = L.Flatten()(L.Embedding(n_users, d, name="gmf_user_emb")(u)); q = L.Flatten()(L.Embedding(n_items, d, name="gmf_item_emb")(i))
    g = L.Multiply(name="gmf_vector")([p, q])
    m = mlp_branch(u, i, n_users, n_items, d, L)
    z = L.Concatenate(name="neumf_concat")([g, m])
    return K.Model([u, i], L.Dense(1, activation="sigmoid", name="neumf_out")(z), name="NeuMF")


def init_neumf_from(neumf, gmf, mlp, alpha=0.5):
    """He et al. (2017): copy the pre-trained GMF / MLP weights into NeuMF; output layer h = [alpha*h_gmf ; (1-alpha)*h_mlp]."""
    for n in ("gmf_user_emb", "gmf_item_emb"): neumf.get_layer(n).set_weights(gmf.get_layer(n).get_weights())
    for n in ("mlp_user_emb", "mlp_item_emb", "mlp_1", "mlp_2", "mlp_3"): neumf.get_layer(n).set_weights(mlp.get_layer(n).get_weights())
    hg, bg = gmf.get_layer("gmf_out").get_weights(); hm, bm = mlp.get_layer("mlp_out").get_weights()
    neumf.get_layer("neumf_out").set_weights([np.vstack([alpha * hg, (1 - alpha) * hm]), alpha * bg + (1 - alpha) * bm])


class Cross:
    """factory for the wide component's cross-product layer (user favourite genre x item genre)."""

    @staticmethod
    def layer():
        tf, K = _keras()

        class CrossLayer(K.layers.Layer):
            def call(self, inputs):
                a, b = inputs
                return K.ops.reshape(K.ops.einsum("bi,bj->bij", a, b), (-1, a.shape[-1] * b.shape[-1]))

            def compute_output_shape(self, shapes):
                return (shapes[0][0], shapes[0][-1] * shapes[1][-1])
        return CrossLayer


def build_wide_deep(data, fav_genre, d=16, wide="cross"):
    """wide: Dense(1) on [item genres | favourite-genre x item-genre crosses];  deep: the MLP branch;  logits are summed -> sigmoid."""
    tf, K = _keras(); L = K.layers; G = data.n_genres
    u, i = K.Input((1,), name="user"), K.Input((1,), name="item")
    fav = np.eye(G, dtype=np.float32)[fav_genre]
    fav_e = L.Flatten()(L.Embedding(data.n_users, G, embeddings_initializer=K.initializers.Constant(fav), trainable=False, name="fav_genre_table")(u))
    gen_e = L.Flatten()(L.Embedding(data.n_items, G, embeddings_initializer=K.initializers.Constant(data.G), trainable=False, name="item_genre_table")(i))
    parts = [gen_e] + ([Cross.layer()(name="genre_cross")([fav_e, gen_e])] if wide == "cross" else [])
    wide_in = L.Concatenate(name="wide_features")(parts) if len(parts) > 1 else parts[0]
    wide_logit = L.Dense(1, activation=None, name="wide_logit")(wide_in)
    deep = mlp_branch(u, i, data.n_users, data.n_items, d, L)
    deep_logit = L.Dense(1, activation=None, name="deep_logit")(deep)
    out = L.Activation("sigmoid", name="sigmoid")(L.Add(name="wide_plus_deep")([wide_logit, deep_logit]))
    return K.Model([u, i], out, name="WideDeep")


def build_wide_only(data, fav_genre):
    """memorisation-only model: sigmoid(Dense(1) on [item genres | favourite-genre x item-genre crosses]) — no IDs, no deep part."""
    tf, K = _keras(); L = K.layers; G = data.n_genres
    u, i = K.Input((1,), name="user"), K.Input((1,), name="item")
    fav = np.eye(G, dtype=np.float32)[fav_genre]
    fav_e = L.Flatten()(L.Embedding(data.n_users, G, embeddings_initializer=K.initializers.Constant(fav), trainable=False, name="fav_genre_table")(u))
    gen_e = L.Flatten()(L.Embedding(data.n_items, G, embeddings_initializer=K.initializers.Constant(data.G), trainable=False, name="item_genre_table")(i))
    wide_in = L.Concatenate(name="wide_features")([gen_e, Cross.layer()(name="genre_cross")([fav_e, gen_e])])
    return K.Model([u, i], L.Dense(1, activation="sigmoid", name="wide_logit")(wide_in), name="WideOnly")


def user_fav_genre(data):
    prof = np.zeros((data.n_users, data.n_genres))
    np.add.at(prof, data.train.u.values, data.G[data.train.i.values])
    return prof.argmax(1)


def sample_negatives(data, users, n_per, rng):
    """uniform random items the user has not interacted with in TRAIN (rejection sampling, vectorised)."""
    u = np.repeat(users, n_per); neg = rng.integers(0, data.n_items, len(u))
    bad = data.train_mat[u, neg]
    while bad.any():
        neg[bad] = rng.integers(0, data.n_items, bad.sum()); bad = data.train_mat[u, neg]
    return neg


def pair_scores(model, data, users=None, items=None, batch=65536):
    """predicted probability for every (user, item) pair -> (n_users x n_items) matrix, or for given aligned arrays."""
    if users is None:
        out = np.zeros((data.n_users, data.n_items), np.float32); it = np.arange(data.n_items)
        step = max(1, batch // data.n_items)
        for s in range(0, data.n_users, step):
            us = np.arange(s, min(s + step, data.n_users))
            uu, ii = np.repeat(us, data.n_items), np.tile(it, len(us))
            out[us] = model.predict([uu, ii], batch_size=batch, verbose=0).reshape(len(us), data.n_items)
        return out
    return model.predict([users, items], batch_size=batch, verbose=0).ravel()


def val_sampled(model, data):
    """cheap validation metric used for early stopping: HR@10 / NDCG@10 of the validation item among 99 sampled negatives."""
    n = data.n_users
    items = np.hstack([data.val_item[:, None], data.neg]); u = np.repeat(np.arange(n), 100)
    s = pair_scores(model, data, u, items.ravel()).reshape(n, 100)
    r = 1 + (s[:, 1:] > s[:, [0]]).sum(1)
    h, nd = hr_ndcg(r, 10); return h.mean(), nd.mean()


def train_pair_model(model, data, epochs=30, neg=4, batch=512, lr=1e-3, seed=0, patience=3, label="", verbose=True, extra_inputs=None):
    """Binary cross-entropy training with `neg` fresh random negatives per positive every epoch; best epoch (val NDCG@10, sampled) is restored."""
    tf, K = _keras(); K.utils.set_random_seed(seed)
    model.compile(optimizer=K.optimizers.Adam(lr), loss="binary_crossentropy")
    rng = np.random.default_rng(seed); pu, pi = data.train.u.values, data.train.i.values
    best, best_w, bad, hist = -1, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        nu = np.repeat(pu, neg); ni = sample_negatives(data, pu, neg, rng)
        U = np.concatenate([pu, nu]); I = np.concatenate([pi, ni]); Y = np.concatenate([np.ones(len(pu)), np.zeros(len(nu))]).astype("float32")
        p = rng.permutation(len(U)); U, I, Y = U[p], I[p], Y[p]
        loss = model.fit([U, I], Y, batch_size=batch, epochs=1, verbose=0, shuffle=False).history["loss"][0]
        secs = time.time() - t0
        h, nd = val_sampled(model, data); hist.append({"epoch": ep, "loss": loss, "val_HR@10": h, "val_NDCG@10": nd, "seconds": secs})
        if verbose: print(f"  {label} ep {ep:2d}  loss {loss:.4f}  val HR@10 {h:.3f}  NDCG@10 {nd:.3f}  ({secs:.1f}s)")
        if nd > best: best, best_w, bad = nd, model.get_weights(), 0
        else:
            bad += 1
            if bad >= patience: break
    model.set_weights(best_w)
    return pd.DataFrame(hist)


def eval_pair_model(model, data):
    S = pair_scores(model, data)
    row, r_full = result_row(S, data)
    return row, r_full, S


def save_run(name, row, r_full, hist=None):
    np.savez(ART / f"run_{name}.npz", ranks=r_full)
    json.dump({"row": {k: float(v) for k, v in row.items()}, "epochs": None if hist is None else int(len(hist)),
               "seconds": None if hist is None else float(hist.seconds.sum())}, open(ART / f"run_{name}.json", "w"))


def load_run(name):
    try:
        j = json.load(open(ART / f"run_{name}.json")); return j, np.load(ART / f"run_{name}.npz")["ranks"]
    except Exception:
        return None, None


# ============================================================================= softmax (query tower) models
def build_softmax(n_cat, data, d=32, hidden=64, use_id=True, id_dim=32, use_gmix=False, hist_dim=0, use_hour=False, hour_dim=4, name="softmax_dnn", psi_act="relu", dropout=0.0, l2=0.0):
    """psi(x): concat(user-ID embedding, recent-genre mix, mean embedding of recent items, hour-of-day embedding) -> Dense -> Dense(d); output softmax(psi V^T)."""
    tf, K = _keras(); L = K.layers
    ins, feats = [], []
    if use_id:
        u = K.Input((1,), name="user"); ins.append(u); feats.append(L.Flatten()(L.Embedding(data.n_users, id_dim, name="user_emb")(u)))
    if use_gmix:
        g = K.Input((data.n_genres,), name="gmix"); ins.append(g); feats.append(g)
    if hist_dim:
        h = K.Input((data.hist_k,), dtype="int32", name="hist"); ins.append(h)
        e = L.Embedding(data.n_items + 1, hist_dim, name="hist_item_emb")(h)
        m = K.ops.cast(K.ops.expand_dims(K.ops.not_equal(h, 0), -1), "float32")
        feats.append(L.Lambda(lambda z: K.ops.sum(z[0] * z[1], axis=1) / K.ops.maximum(K.ops.sum(z[1], axis=1), 1.0), output_shape=(hist_dim,), name="mean_recent_items")([e, m]))
    if use_hour:
        t = K.Input((1,), dtype="int32", name="hour"); ins.append(t); feats.append(L.Flatten()(L.Embedding(4, hour_dim, name="hour_emb")(t)))
    x = L.Concatenate(name="query_features")(feats) if len(feats) > 1 else feats[0]
    x = L.Dense(hidden, activation="relu", name="hidden")(x)
    if dropout: x = L.Dropout(dropout)(x)
    psi = L.Dense(d, activation=psi_act, name="psi")(x)
    out = L.Dense(n_cat, activation="softmax", name="softmax_V", kernel_regularizer=K.regularizers.l2(l2) if l2 else None)(psi)
    return K.Model(ins, out, name=name)


def softmax_inputs(spec, ex):
    """order/shape the example dict `ex` (train examples or eval_inputs) according to the model's input names."""
    m = {"user": ex["u"].reshape(-1, 1), "gmix": ex["gmix"], "hist": ex["hist"].astype("int32"), "hour": np.asarray(ex["hour"]).reshape(-1, 1).astype("int32")}
    return [m[n] for n in spec]


def input_names(model):
    return [i.name.split(":")[0] for i in model.inputs]


def catalog_scores(probs, data, cat_items):
    S = np.full((data.n_users, data.n_items), -np.inf); S[:, cat_items] = probs; return S


def fit_softmax(model, data, ex, cat_items, cat_mask, epochs=40, patience=4, batch=512, lr=2e-3, seed=0, label="", verbose=False):
    """sparse categorical cross-entropy over the catalog subset; early stopping on validation NDCG@10 (full ranking inside the catalog)."""
    tf, K = _keras(); K.utils.set_random_seed(seed)
    model.compile(optimizer=K.optimizers.Adam(lr), loss="sparse_categorical_crossentropy")
    names = input_names(model); X = softmax_inputs(names, ex); y = ex["y"]; Xv = softmax_inputs(names, data.eval_inputs("val"))
    best, best_w, bad, hist = -1, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time(); loss = model.fit(X, y, batch_size=batch, epochs=1, verbose=0, shuffle=True).history["loss"][0]; secs = time.time() - t0
        S = catalog_scores(model.predict(Xv, batch_size=2048, verbose=0), data, cat_items); nd = summ(ranks(S, data, "val", cat_mask))["NDCG@10"]
        hist.append({"epoch": ep, "loss": loss, "val_NDCG@10": nd, "seconds": secs})
        if verbose: print(f"  {label} ep {ep:2d} loss {loss:.4f} val NDCG@10 {nd:.4f} ({secs:.1f}s)")
        if nd > best: best, best_w, bad = nd, model.get_weights(), 0
        else:
            bad += 1
            if bad >= patience: break
    model.set_weights(best_w)
    return pd.DataFrame(hist)


def softmax_test_scores(model, data, cat_items, split="test", hour=None):
    Xt = softmax_inputs(input_names(model), data.eval_inputs(split, hour=hour))
    return catalog_scores(model.predict(Xt, batch_size=2048, verbose=0), data, cat_items)


def bucket_users(data):
    """light / medium / heavy users by number of TRAIN interactions (terciles)."""
    q = np.quantile(data.user_n, [1 / 3, 2 / 3])
    return np.where(data.user_n <= q[0], 0, np.where(data.user_n <= q[1], 1, 2)), q


# ============================================================================= cached NCF runs (so every notebook reuses the same trained models)
def make_pair_model(kind, data, d=16, fav=None):
    if kind == "GMF": return build_gmf(data.n_users, data.n_items, d)
    if kind == "MLP": return build_mlp(data.n_users, data.n_items, d)
    if kind in ("NeuMF", "NeuMF-pre"): return build_neumf(data.n_users, data.n_items, d)
    if kind == "WideDeep": return build_wide_deep(data, fav if fav is not None else user_fav_genre(data), d)
    if kind == "WideOnly": return build_wide_only(data, fav if fav is not None else user_fav_genre(data))
    raise ValueError(kind)


def ensure_pair_run(data, kind, d=16, seed=0, epochs=30, lr=1e-3, patience=3, tag="", init=None, force=False, verbose=False):
    """Train (or load from artifacts/) one NCF-family model. init = (gmf_model, mlp_model) for NeuMF-pre. Returns model, result row, per-user ranks, history."""
    name = f"{kind}_d{d}_s{seed}{tag}"; wf = ART / f"{name}.weights.h5"; hf = ART / f"{name}_hist.csv"
    model = make_pair_model(kind, data, d)
    j, r = load_run(name)
    if j is not None and wf.exists() and hf.exists() and not force:
        model.load_weights(wf); return model, j["row"], r, pd.read_csv(hf)
    if init is not None: init_neumf_from(model, *init)
    hist = train_pair_model(model, data, epochs=epochs, lr=lr, seed=seed, patience=patience, label=name, verbose=verbose)
    row, r_full, _ = eval_pair_model(model, data)
    model.save_weights(wf); hist.to_csv(hf, index=False); save_run(name, row, r_full, hist)
    return model, row, r_full, hist
