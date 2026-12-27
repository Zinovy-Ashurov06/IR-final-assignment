# Information Retrieval – Final Project

## Project Overview

This project implements a search engine for English Wikipedia.

The system builds inverted indexes, retrieves and ranks documents
based on user queries, and evaluates the quality and efficiency of
the search results.

## Repository Structure

| File | Description |
|---|---|
| `search_frontend.py` | Flask search engine containing ranking methods and API endpoints. |
| `inverted_index_gcp.py` | Reading and writing inverted indexes using local storage or Google Cloud Storage. |
| `build_indexes_gcp.ipynb` | Construction of the full body, title and anchor text indexes. |
| `build_pageviews.ipynb` | Preparation of Wikipedia page-view data. |
| `benchmark.py` | Evaluation of retrieval quality and response time. |
| `queries_train.json` | Training queries and relevance judgments. |
| `requirements.txt` | Required Python dependencies. |
| `run_frontend_in_gcp.sh` | Deployment instructions for Google Cloud Platform. |
| `startup_script_gcp.sh` | Virtual machine environment configuration. |
| `run_frontend_in_colab.ipynb` | Running and testing the search engine in Colab. |


## Index Construction

The full Wikipedia dataset is processed in
`build_indexes_gcp.ipynb`.

Three inverted indexes are constructed:

- Title index
- Body index
- Anchor text index

Each index contains posting lists that map terms to document IDs
and their term frequencies.

The indexing process also prepares the following metadata:

- `body_metadata.pkl`: Document count, document lengths,
  document vector norms and average document length.
- `titles.pkl`: Mapping between document IDs and article titles.
- `pagerank.pkl`: Precomputed PageRank scores from the dataset.
- `pageviews.pkl`: Article page-view counts prepared separately
  using `build_pageviews.ipynb`.

The resulting indexes and metadata are stored in Google Cloud
Storage:

`gs://assiment3-2027-final-indexes`


## Search Engine Implementation

The search engine is implemented in `search_frontend.py` using
the Flask framework.

### Main Functions

| Function | Description |
|---|---|
| `tokenize()` | Normalizes query text, extracts tokens and filters stopwords. |
| `read_posting_smart()` | Reads posting lists from local storage when available, with GCS as a fallback. |
| `binary_rank()` | Ranks documents according to the number of distinct matching query terms. Used for title and anchor text ranking. |
| `cosine_rank()` | Ranks documents using TF-IDF weights and cosine similarity. Used for body ranking. |
| `combined_rank()` | Combines title, body and anchor rankings using weighted Reciprocal Rank Fusion (RRF). |
| `get_pagerank()` | Returns precomputed PageRank scores for requested documents. |
| `get_pageview()` | Returns page-view counts for requested documents. |

### Combined Ranking

The main search method combines three rankings:

| Ranking Method | Weight | Maximum Candidates |
|---|---:|---:|
| Title | 0.4 | 250 |
| Body | 0.4 | 400 |
| Anchor text | 0.2 | 250 |

The RRF constant is set to 60.

The final ranking returns up to 100 documents, including their
document IDs and article titles.

### Efficiency

The search engine uses local-first posting-list access,
precomputed document vector norms, candidate limits,
high-document-frequency filtering and partial sorting to improve
retrieval efficiency.

Query results are recalculated for every request and are not cached.


## API Endpoints

The Flask application provides the following endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/search` | GET | Combined ranking using weighted RRF. |
| `/search_body` | GET | Body ranking using TF-IDF and cosine similarity. |
| `/search_title` | GET | Binary ranking using article titles. |
| `/search_anchor` | GET | Binary ranking using anchor text. |
| `/get_pagerank` | POST | Returns PageRank scores for a list of document IDs. |
| `/get_pageview` | POST | Returns page-view counts for a list of document IDs. |

### Example Search Request

`GET /search?query=Mount+Everest`

The response is a JSON list containing ranked document IDs
and their corresponding article titles.

### Example PageRank Request

`POST /get_pagerank`

The request body contains a JSON list of Wikipedia document IDs,
for example `[12, 25, 37]`.

The response contains the corresponding PageRank scores in
the same order.

The page-view endpoint follows the same request and response format.


## Installation and Configuration

### Python Environment

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Index Storage

The full Wikipedia indexes and metadata are stored in the
following Google Cloud Storage bucket:

`gs://assiment3-2027-final-indexes`

The search engine supports local posting-list access with Google
Cloud Storage as a fallback.

### Environment Variables

| Variable | Description |
|---|---|
| `IR_INDEX_DIR` | Directory containing local index data and metadata. |
| `IR_LOCAL_INDEX_DIR` | Directory containing local posting-list files. |
| `IR_GCS_BUCKET` | Google Cloud Storage bucket containing the indexes. |
| `IR_BODY_HIGH_DF_RATIO` | Document-frequency filtering threshold for combined body ranking. Default: 0.35. |
| `IR_LAZY_TITLES` | Enables lazy loading of article titles when set to 1. |

Authorized Google Cloud credentials are required when accessing
GCS through the Google Cloud Storage client.

Credentials are not included in the repository.


## Running the Search Engine

### Running on Google Cloud Platform

The following files provide instructions for deploying the
search engine on a Google Cloud virtual machine:

- `run_frontend_in_gcp.sh`
- `startup_script_gcp.sh`

The deployment process includes configuring the virtual machine,
installing dependencies and providing access to the Google Cloud
Storage bucket.

After the environment and index configuration are prepared,
the Flask application can be started using:

```bash
python search_frontend.py
```

The application runs on port 8080.

To perform a test query:

```bash
curl "http://localhost:8080/search?query=computer+science"
```

### Running in Google Colab

The notebook `run_frontend_in_colab.ipynb` provides an alternative
environment for developing and testing the search engine.

## Evaluation

The search engine is evaluated using `benchmark.py` and the
30 training queries in `queries_train.json`.

To evaluate a running search engine:

```bash
python benchmark.py \
    --base http://localhost:8080 \
    --queries queries_train.json
```

For a remotely deployed search engine, replace `localhost`
with the public IP address of the virtual machine.

The evaluation measures:

- Average Precision@10 (AP@10).
- Harmonic mean of Precision@5 and F1@30.
- Average retrieval time.
- Maximum retrieval time.

The benchmark also verifies the functionality of the search
endpoints and their response formats.

