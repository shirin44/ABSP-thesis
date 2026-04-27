# ABSP — Attention-Based Semantic Preservation

**MSc Thesis Experiment**

Context compression method for Retrieval-Augmented Generation (RAG) pipelines.
ABSP scores each word by its structural importance — the column-sum of an aggregated
attention matrix from a lightweight distilgpt2 proxy model — and retains the top-scoring
words up to a target compression ratio before passing the compressed context to
Mistral-7B-Instruct for answer generation.

---

## Experiment at a Glance

| Parameter | Value |
|---|---|
| Generation model | Mistral-7B-Instruct-v0.2 |
| Proxy model | distilgpt2 (CPU, attention scoring only) |
| Datasets | TriviaQA (`rc`) and HotpotQA (`distractor`) |
| Examples per dataset | 100 |
| Compression ratios | 0.2, 0.4, 0.6 (fraction of words kept) |
| Total runs | 2 × 4 × 3 × 100 = **2,400** |
| Metrics | Token F1, K-Precision, SelfCheckGPT |

**Baselines:** No Compression, Random Pruning, LLMLingua-2

---

## Reproducing the Experiment

1. Open `ABSP_thesis.ipynb` in **Google Colab** with a GPU runtime (T4 or better recommended).
2. Add your HuggingFace access token to **Colab Secrets** (key icon, left sidebar) with key name `HF_TOKEN`.  
   Mistral-7B-Instruct-v0.2 is a gated model — you need to [accept the licence](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) first.
3. Run **Section 1** (Installation), then **Runtime → Restart session**.
4. Run all remaining sections in order (2 through 11).
5. Results are auto-saved to CSV every 50 runs and checkpointed to Google Drive (`MyDrive/ABSP_thesis_results/`).

**Estimated runtime:** ~2 hours on T4 · ~1 hour on L4 or A100

---

## Repository Contents

| File | Description |
|---|---|
| `ABSP_thesis.ipynb` | Full reproducibility notebook (11 sections, fully documented) |
| `F1.png` | Token F1 bar charts across datasets and compression ratios |
| `faithfulness.png` | K-Precision bar charts |
| `consistency.png` | SelfCheckGPT consistency bar charts |

---

## Environment

All package versions are pinned inside Section 1 of the notebook.
Key dependencies: `transformers==4.40.2`, `bitsandbytes==0.44.0`, `llmlingua==0.2.2`,
`sentence-transformers==2.7.0`, `datasets==2.19.1`.
