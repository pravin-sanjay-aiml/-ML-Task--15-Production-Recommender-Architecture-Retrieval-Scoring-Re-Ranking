"""
Shared helpers for Task 11 notebooks (Recommendation Systems Foundations & Content-Based Filtering).

The *learning* code (pivot, TF-IDF, cosine similarity, user profiles, recommend_for_user ...)
lives inside the notebooks. This file only holds the repeated plumbing:
  - data loading / text-column preparation
  - build_item_matrix(): the item-feature matrix used from Phase 6 onward
  - ScoreKeeper: collects PASS/FAIL checks + metrics per phase -> scores/phaseNN.json
  - Evaluator: time-based train/val/test split + ranking metrics (Precision/Recall/HitRate/NDCG@K)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
SCORE_DIR = BASE / "scores"
SCORE_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------- data
def load_data():
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    tags = pd.read_csv(DATA_DIR / "tags.csv")
    return movies, ratings, tags


def _clean_genres(g):
    g = g.replace("(no genres listed)", "")
    g = g.replace("Sci-Fi", "SciFi").replace("Film-Noir", "FilmNoir")
    return g.replace("|", " ")


def add_text_columns(movies, tags):
    """Adds genres_text, tags_text, year, year_scaled, decade to a copy of movies."""
    movies = movies.copy()
    movies["genres_text"] = movies["genres"].map(_clean_genres)

    t = tags.copy()
    t["tag"] = t["tag"].astype(str).str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True)
    tag_text = t.groupby("movieId")["tag"].apply(" ".join)
    movies["tags_text"] = movies["movieId"].map(tag_text).fillna("")

    year = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    movies["year_missing"] = year.isna()
    movies["year"] = year.fillna(year.median())
    movies["year_scaled"] = (movies["year"] - movies["year"].min()) / (movies["year"].max() - movies["year"].min())
    movies["decade"] = (movies["year"] // 10 * 10).astype(int)
    return movies


def item_popularity(movies, ratings):
    """log-scaled rating count in [0,1], aligned with movies order."""
    counts = ratings.groupby("movieId").size().reindex(movies["movieId"]).fillna(0).values
    return np.log1p(counts) / np.log1p(counts.max())


def build_item_matrix(movies, tag_weight=0.5, year_mode=None, year_weight=0.3,
                      use_idf=True, tag_min_df=2):
    """
    Item feature matrix (rows L2-normalised) = [ genre TF-IDF | tag_weight * tag TF-IDF | year_weight * year block ]
    year_mode: None | 'scaled' (one min-max column) | 'decade' (one-hot decades)
    """
    G = TfidfVectorizer(stop_words="english", use_idf=use_idf).fit_transform(movies["genres_text"])
    blocks = [G]
    if tag_weight > 0:
        T = TfidfVectorizer(stop_words="english", use_idf=use_idf, min_df=tag_min_df,
                            sublinear_tf=True).fit_transform(movies["tags_text"])
        blocks.append(tag_weight * T)
    if year_mode == "scaled":
        blocks.append(year_weight * sparse.csr_matrix(movies[["year_scaled"]].values))
    elif year_mode == "decade":
        D = pd.get_dummies(movies["decade"]).values.astype(float)
        blocks.append(year_weight * sparse.csr_matrix(D))
    return normalize(sparse.hstack(blocks).tocsr())


def rank_items(scores, exclude_idx, top_n=10, pop=None):
    """Indices of the top_n highest scores, skipping exclude_idx; ties broken by popularity."""
    s = np.asarray(scores, dtype=float).copy()
    if pop is not None:
        s = s + 1e-6 * pop
    s[list(exclude_idx)] = -np.inf
    top = np.argpartition(-s, top_n)[:top_n]
    return top[np.argsort(-s[top], kind="stable")]


def genre_set(g):
    return set(g.split("|")) - {"(no genres listed)"}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 0.0


# ----------------------------------------------------------------------------- scoring
def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


class ScoreKeeper:
    """Collects PASS/FAIL rubric checks + numeric metrics for one phase and saves them to scores/."""

    def __init__(self, phase, title, notebook):
        self.phase, self.title, self.notebook = phase, title, notebook
        self.checks, self.metrics = [], {}

    def check(self, name, condition, detail=""):
        ok = bool(condition)
        self.checks.append({"check": name, "passed": ok, "detail": str(detail)})
        print(("✅ PASS  " if ok else "❌ FAIL  ") + name + (f"   → {detail}" if detail != "" else ""))
        return ok

    def metric(self, name, value):
        self.metrics[name] = value

    @property
    def score(self):
        return 100.0 * sum(c["passed"] for c in self.checks) / max(len(self.checks), 1)

    def save(self):
        passed = sum(c["passed"] for c in self.checks)
        out = {"phase": self.phase, "title": self.title, "notebook": self.notebook,
               "checks_passed": passed, "checks_total": len(self.checks), "score": round(self.score, 1),
               "checks": self.checks, "metrics": self.metrics,
               "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(SCORE_DIR / f"phase{self.phase:02d}.json", "w") as f:
            json.dump(out, f, indent=2, default=_jsonable)
        print(f"\n=== Phase {self.phase} score: {passed}/{len(self.checks)} checks passed = {self.score:.1f}% "
              f"(saved to scores/phase{self.phase:02d}.json) ===")


# ----------------------------------------------------------------------------- evaluation
class Evaluator:
    """
    Per-user chronological split: first 70% of each user's ratings = train, next 15% = val, last 15% = test.
    Positives = held-out ratings >= 4.  phase='val' -> fit on train, score on val;
    phase='test' -> fit on train+val, score on test.  Items already seen in the fit data are never recommended.
    """

    def __init__(self, movies, ratings, K=10, train_frac=0.70, val_frac=0.15):
        self.K = K
        self.n_items = len(movies)
        self.users = np.sort(ratings["userId"].unique())
        self.uix = pd.Series(np.arange(len(self.users)), index=self.users)
        self.mix = pd.Series(np.arange(len(movies)), index=movies["movieId"].values)
        r = ratings.sort_values(["userId", "timestamp", "movieId"]).copy()
        grp = r.groupby("userId")
        r["pos"] = grp.cumcount() / grp["userId"].transform("size")
        r["split"] = np.select([r["pos"] < train_frac, r["pos"] < train_frac + val_frac], ["train", "val"], "test")
        r["u"] = self.uix[r["userId"]].values
        r["i"] = self.mix[r["movieId"]].values
        self.r = r

    def _mat(self, df, values=None):
        v = np.ones(len(df)) if values is None else values
        return sparse.csr_matrix((v, (df["u"].values, df["i"].values)), shape=(len(self.users), self.n_items))

    def fold(self, phase):
        r = self.r
        if phase == "val":
            return r[r.split == "train"], r[(r.split == "val") & (r.rating >= 4)]
        return r[r.split.isin(["train", "val"])], r[(r.split == "test") & (r.rating >= 4)]

    def popularity_scores(self, phase):
        fit, _ = self.fold(phase)
        c = np.bincount(fit["i"].values, minlength=self.n_items).astype(float)
        p = np.log1p(c) / np.log1p(c.max())
        return np.tile(p, (len(self.users), 1)), p

    def content_scores(self, X, phase, mode="liked", tau=None):
        """Vectorised user profiles (rating-weighted sum of liked item vectors) -> cosine-style scores.
        tau: optional recency decay — a rating that is `age` positions before the user's latest one gets weight exp(-age/tau)."""
        fit, _ = self.fold(phase)
        age = fit.groupby("u").cumcount(ascending=False)       # 0 = user's most recent rating in the fit data
        if mode == "liked":
            keep = (fit["rating"] >= 4).values
            d, w = fit[keep], fit["rating"].values[keep]
            age = age.values[keep]
        else:  # 'centered': every rating, minus the user's mean rating (dislikes push away)
            d = fit
            w = (fit["rating"] - fit.groupby("u")["rating"].transform("mean")).values
            age = age.values
        if tau is not None:
            w = w * np.exp(-age / tau)
        P = normalize(self._mat(d, w) @ X)          # unit-length profile -> scores are cosine similarities
        return (P @ X.T).toarray()

    def random_scores(self, seed=0):
        return np.random.default_rng(seed).random((len(self.users), self.n_items))

    def metrics(self, S, phase):
        K = self.K
        fit, target = self.fold(phase)
        _, pop = self.popularity_scores(phase)
        S = S + 1e-6 * pop            # deterministic tie-break by popularity
        S[self._mat(fit).toarray().astype(bool)] = -np.inf
        T = self._mat(target).toarray().astype(bool)
        n_pos = T.sum(1)
        keep = n_pos > 0
        top = np.argpartition(-S, K, axis=1)[:, :K]
        order = np.argsort(-np.take_along_axis(S, top, 1), axis=1, kind="stable")
        top = np.take_along_axis(top, order, 1)
        hits = np.take_along_axis(T, top, 1)
        disc = 1.0 / np.log2(np.arange(2, K + 2))
        dcg = (hits * disc).sum(1)
        idcg = np.array([disc[:min(K, int(n))].sum() for n in n_pos])
        h = hits.sum(1)
        out = {
            f"Precision@{K}": float((h / K)[keep].mean()),
            f"Recall@{K}": float((h[keep] / n_pos[keep]).mean()),
            f"HitRate@{K}": float((h > 0)[keep].mean()),
            f"NDCG@{K}": float((dcg[keep] / idcg[keep]).mean()),
            "Coverage": float(len(np.unique(top[keep])) / self.n_items),
            "users_evaluated": int(keep.sum()),
        }
        return out
