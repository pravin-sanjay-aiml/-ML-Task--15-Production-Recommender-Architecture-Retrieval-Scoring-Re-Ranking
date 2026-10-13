
### Recommender production-readiness summary — MovieLens, Tasks 11–15
**1 · Architecture.** Three stages: *candidate generation* (two-tower + FAISS ANN over the whole catalog → 100 unseen candidates) → *scoring* (Task 14 NeuMF, cross-features, 100 candidates) → *re-ranking* (seen-item filter, freshness bonus 0.05, MMR λ = 0.7, franchise de-duplication). Embeddings/index are built **offline**; the query tower, scorer and re-ranker run **online**.

**2 · Retrieval and its recall trade-off.** Two-tower (user ID + recent-genre mix | item ID + genres, d = 32, in-batch sampled softmax with logQ correction) reaches NDCG@10 0.0408 vs ALS 0.0358 and puts the held-out movie in its top-100 35.0% of the time — **this is the ceiling for everything downstream**. Dot product favours popular (large-norm) items (Phase 2: top-10 popularity percentile 0.855 vs cosine 0.807). On a 200 k-item catalog IVF (nprobe=64) gives recall@100 = 0.956 at 0.2 ms/query (5.3× faster than NumPy brute force); on the real 9.7 k catalog exact search is already 0.081 ms, so ANN is not needed there.

**3 · Scoring.** NeuMF on the 100 candidates gives NDCG@10 0.0337 vs 0.0263 for NeuMF over the *whole* catalog (difference CI [0.0023, 0.0123]); top-10 overlap with the brute-force list is only 60% — the retrieval pre-filter *changes* the list (here for the better), it does not merely approximate it.

**4 · Re-ranking.** Final vs raw scored list: NDCG@10 0.0309 vs 0.0337 (CI of the difference [-0.0116, 0.0061] — not distinguishable from 0), diversity 0.858 vs 0.748. Without the seen-item rule 59% of NeuMF's top-10 would be already-watched movies.

**5 · Latency (CPU toy, single request).** p50 15.1 ms / p99 23.2 ms against a 100 ms budget; bottleneck = **scoring** (framework overhead; compiling with `tf.function` made scoring 17.6× and the query tower 6.1× faster).

**6 · Monitoring and A/B.** Track offline NDCG on rolling windows (noise sd ≈ 0.013, so alert only on large drops), retrieval-scoring sync (scoring's top-1 inside candidates: 63%), latency p50/p95/p99, coverage/exposure, embedding drift and index age. Ship retrieval and scoring changes as **separate** A/B tests (shadow → canary → full) with a combined confirmation test.

**Known limitations.** 610 test users and one hidden movie each → wide CIs; popularity-leaning scores; the item-cold-start path is not served until the next index rebuild (Exercise 4); latency numbers come from a toy CPU setup.
