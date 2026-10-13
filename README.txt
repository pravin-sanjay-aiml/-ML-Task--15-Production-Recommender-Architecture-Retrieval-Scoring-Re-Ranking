Task 15 — Production recommender (two-tower retrieval -> FAISS -> NeuMF scoring -> re-ranking)
Open Task15_Scorecard.html first (completion score per phase + key results).
Notebooks 01-08 = phases, 09 = exercises 1-5, all already executed with outputs.
Re-run everything: pip install -r requirements.txt ; python run_all.py
Shared code: rec_pipeline.py (two-tower, FAISS pipeline), dl_utils.py (data split, metrics, NeuMF). Trained weights/embeddings: artifacts/ (item_embeddings.npy = Phase 3 deliverable). Summary page: production_readiness.md
Completion % = rubric checks passed, NOT model accuracy.
