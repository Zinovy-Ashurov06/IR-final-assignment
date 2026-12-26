# Information Retrieval Final Project Report: English Wikipedia Search Engine

## 1. Student Details & Submission Links

* **Course:** Information Retrieval (4406-1-372), Winter 2026–2027
* **Student IDs & Emails:** `[TODO: Fill student 1 ID/email and student 2 ID/email]`
* **GitHub Repository:** `[TODO: Fill public GitHub repo URL, including README.md]`
* **Public GCS Bucket:** `gs://assiment3-2027-final-indexes` (`[TODO: Verify public read access and paste exact public URL if required]`)
* **Live GCP Endpoint:** `[TODO: Fill reserved public IP/URL for January 6–8, 2027 testing window]`

## 2. System Overview & Ranking Methods

The frontend (`search_frontend.py`) serves Flask endpoints backed by `InvertedIndex` (`inverted_index_gcp.py`) with local-first shard routing (`IR_LOCAL_INDEX_DIR`) and GCS fallback (`IR_GCS_BUCKET`), lazy/guarded artifact loading, and **zero query-result caching**.

Supported ranking & retrieval methods:

1. **Body TF-IDF Cosine Similarity (`/search_body`)**
2. **Title Binary Ranking (`/search_title`)**
3. **Anchor Binary Ranking (`/search_anchor`)**
4. **PageRank (`/get_pagerank`)**
5. **Page Views (`/get_pageview`)**
6. **Combined Search (`/search`)**: Reciprocal Rank Fusion (RRF) with weights `(title=0.4, body=0.4, anchor=0.2)` and `k_0 = 60`, truncating final output to top 100 via `nsmallest`.

## 3. Key Experiments & Evaluation

Evaluated on `queries_train.json` ($n = 30$) with uncached repeated runs (`--repeat 2`):

| Version / Branch | Commit / Notes | Mean Latency | Max Latency | AP@10 | HM(P@5, F1@30) | Efficiency Tier (Rubric) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (`main` / `bench_v2`) | `9b0f06e` local-first index reads | `1.377s` | — | `0.3193` | `0.2723` | 1–1.5s (6/7 pts) |
| `exp/stopword-trim` (run 1) | Stopword/token experiment | `1.409s` | `4.110s` | `0.3193` | `0.2723` | 1–1.5s (6/7 pts) |
| `exp/stopword-trim` (final) | Missing `posting_locs` guard + `nsmallest` | `1.389s` | `4.161s` | `0.3193` | `0.2723` | 1–1.5s (6/7 pts) |
| `main` (latest check) | `9b0f06e` re-check (repeat smoke `0.653s`) | `1.509s` | `4.389s` | `0.3193` | `0.2723` | 1–1.5s (6/7 pts) |
| `exp/latency-80-20` | `k` cap (`body=400`, `title/anchor=250`), `df_w > 0.35 N` guard on multi-term body, loop locals | `1.355s` | `3.967s` | `0.3198` | `0.2712` | 1–1.5s (6/7 pts) |

### Key Takeaways

* Relevance stayed well above the minimum requirement ($\text{AP@10} > 0.1$) and held steady around `AP@10 ~ 0.3198` and `HM ~ 0.2712–0.2723`.
* Latency remained in the `1–1.5s` rubric tier (well under the 35s cap), with `exp/latency-80-20` improving both mean (`1.355s`) and max (`3.967s`) relative to the `main` re-check.
* Run-to-run jitter on GCP/GCS is visible (`1.377s` to `1.509s` on identical code), so multi-run averages are essential.

## 4. Qualitative Evaluation (Top-10 Analysis)

* **Strong Query:** `[TODO: Insert 1 query from queries_train.json with strong top-10 results, why ranking signals aligned, and any caveats.]`
* **Weak Query:** `[TODO: Insert 1 query with weaker top-10 results, dominant failure factor (e.g., vocabulary mismatch, high-DF body noise, or anchor sparsity), and concrete next fix.]`

## 5. Presentation Checklist (3–5 Slides)

* Slide 1: Architecture & 5 ranking methods + RRF fusion
* Slide 2: Local-first + GCS serving & no-caching compliance
* Slide 3: Experiment progression (latency vs. AP@10 & HM)
* Slide 4: Qualitative wins/failures & 80/20 tuning trade-offs
* Slide 5: Deployment readiness & limitations

## Appendix: Index Files & Sizes

Paste output from:

```bash
gsutil du -ch gs://assiment3-2027-final-indexes
```

`[TODO: Paste listing here]`