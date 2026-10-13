# -ML-Task--15-Production-Recommender-Architecture-Retrieval-Scoring-Re-Ranking
# Multi-Stage Recommender Pipeline: Candidate Generation, Scoring & Re-Ranking

An end-to-end, production-ready recommendation system built on the **MovieLens (100k)** dataset (610 users, 9,742 movies, 100,836 interactions)[cite: 29].

This repository implements the modern industry-standard **three-stage recommendation architecture**[cite: 29]:
1. **Stage 1 — Candidate Generation (Retrieval):** Two-Tower Deep Neural Network + FAISS Approximate Nearest Neighbors (ANN)[cite: 29, 31, 32]
2. **Stage 2 — Scoring (Ranking):** Deep NeuMF with user-item cross-features[cite: 29, 33]
3. **Stage 3 — Re-Ranking (List-Level Optimization):** MMR diversity, freshness decay bonus, popularity exposure adjustment, and business deduplication rules[cite: 29, 34].

---

##  System Architecture

Evaluating an expressive, computationally intensive neural model across millions of catalog items for every user request is impractical (~2.0 s per request for a 1M catalog)[cite: 29]. The architecture breaks the task into three decoupled stages[cite: 29]:
##  Key Results & Offline Evaluation

All pipeline stages pass 100% of benchmark validation suites[cite: 29, 30, 31, 32, 33, 34, 35, 36]:

| Pipeline Stage | Model / Strategy | Metric Evaluated | Performance | Key Insights |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Retrieval)** | Two-Tower (d=32, sampled softmax + logQ)[cite: 31] | **NDCG@10**<br>**Recall@100**[cite: 31] | **0.0408**<br>**35.0%**[cite: 31] | Outperforms ALS (0.0358) and NeuMF (0.0263)[cite: 31]. Sets the theoretical ceiling for downstream stages[cite: 31, 36]. |
| **ANN Indexing** | FAISS `IVFFlat` (`nlist=1024, nprobe=64`)[cite: 32] | **Recall@100**<br>**Latency**[cite: 32] | **0.956**<br>**0.20 ms**[cite: 32] | 5.3× faster lookup vs. brute-force search while preserving 95.6% of exact top-100 items[cite: 32]. |
| **Stage 2 (Scoring)** | NeuMF (GMF + MLP Cross Features)[cite: 33] | **NDCG@10**<br>**Top-10 Overlap**[cite: 33] | **0.0337**<br>**59.5%**[cite: 33] | Re-ranks 100 candidates[cite: 33]. Retrieval pre-filtering safely prunes noise while cutting inference compute[cite: 29, 33]. |
| **Stage 3 (Re-Ranking)** | Business Rules + Freshness + MMR ($\lambda=0.7$)[cite: 34] | **Genre ILD**<br>**NDCG@10**[cite: 34] | **0.8577**<br>**0.0309**[cite: 34] | Increases diversity by **+14.7%** (ILD: 0.748 $\to$ 0.858) while completely eliminating sequential franchise duplicates (19.8% $\to$ 0%)[cite: 34]. |

---

##  Serving Latency Budget (Target: < 100 ms)

Evaluated across 300 real single-user transactions[cite: 35]:

| Component | Target Budget[cite: 35] | Measured p50[cite: 35] | Measured p99[cite: 35] | Status[cite: 35] |
| :--- | :---: | :---: | :---: | :---: |
| **Query Tower Pass** | 10.0 ms[cite: 35] | 3.80 ms[cite: 35] | 6.00 ms[cite: 35] | ✅ Pass[cite: 35] |
| **ANN Retrieval (FAISS)** | 10.0 ms[cite: 35] | 0.20 ms[cite: 35] | 0.43 ms[cite: 35] | ✅ Pass[cite: 35] |
| **NeuMF Scoring (100 items)** | 60.0 ms[cite: 35] | 10.02 ms[cite: 35] | 16.15 ms[cite: 35] | ✅ Pass[cite: 35] |
| **Re-Ranking & Business Logic** | 10.0 ms[cite: 35] | 0.90 ms[cite: 35] | 1.54 ms[cite: 35] | ✅ Pass[cite: 35] |
| **Network & Overhead** | 10.0 ms[cite: 35] | — | — | — |
| **End-to-End Total** | **100.0 ms**[cite: 35] | **15.05 ms**[cite: 35] | **23.16 ms**[cite: 35] | ✅ **Pass (< 25 ms)**[cite: 35] |

> **Framework Optimization:** Compiling eager Keras evaluation with `@tf.function` reduced dispatch overhead from **12.95 ms $\to$ 0.73 ms (17.6× speedup)**[cite: 35].

---

##  Repository Structure

```text
├── 01_three_stage_architecture.ipynb   # Latency measurement & architecture breakdown
├── 02_similarity_measures.ipynb        # Dot Product vs. Cosine vs. Euclidean & norm bias
├── 03_two_tower.ipynb                  # Two-Tower dual encoder model & sampled softmax
├── 04_ann_search.ipynb                 # FAISS IndexFlatIP vs. IVFFlat latency/recall curves
├── 05_scoring.ipynb                    # NeuMF candidate scoring & full-catalog comparison
├── 06_reranking.ipynb                  # Diversity (MMR), freshness, fairness & deduplication
├── 07_serving_latency.ipynb            # End-to-end p50/p95/p99 serving latency budgets
├── 08_capstone.ipynb                   # Production pipeline, monitoring signals & A/B plan
├── rec_pipeline.py                     # Unified multi-stage pipeline classes and utilities
├── dl_utils.py                         # Deep learning architectures & evaluation helpers
├── recsys_utils.py                     # Recommendation metrics (NDCG, HR, ILD, coverage)
├── requirements.txt                    # Python runtime dependencies
└── production_readiness.md             # One-page production engineering hand-off report

git clone [https://github.com/](https://github.com/)<your-username>/recsys-three-stage-pipeline.git
cd recsys-three-stage-pipeline
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt
pip install faiss-cpu
from rec_pipeline import Data, get_pipeline

D = Data()
pipe = get_pipeline(D)

# Generate final top-10 recommended items for user ID 142
recommendations = pipe.get_recommendations(user_id=142, top_n=10)
print([D.titles[i] for i in recommendations])
