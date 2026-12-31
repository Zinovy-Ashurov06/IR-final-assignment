from collections import Counter
from functools import lru_cache
from heapq import nsmallest
from math import log2, sqrt
import os
from pathlib import Path
import pickle
import re
import threading

from flask import Flask, jsonify, request
from inverted_index_gcp import InvertedIndex

RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

# Fallback stopwords in case NLTK isn't installed on the VM.
FALLBACK_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's",
    "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself",
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not",
    "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll",
    "she's", "should", "shouldn't", "so", "some", "such", "than", "that", "that's",
    "the", "their", "theirs", "them", "themselves", "then", "there", "there's",
    "these", "they", "they'd", "they'll", "they're", "they've", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when",
    "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why",
    "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're",
    "you've", "your", "yours", "yourself", "yourselves",
}

# Extra corpus noise we saw in top terms during dev checks.
CORPUS_STOPWORDS = {
    "category", "references", "also", "external", "links",
    "may", "first", "see", "history", "people", "one", "two",
    "part", "thumb", "including", "second", "following",
    "many", "however", "would", "became",
}

INDEX_DIR = Path(os.environ.get("IR_INDEX_DIR", Path(__file__).resolve().parent / "sample_indexes"))
# Keep local shard reads under home/indexes instead of hardcoding a personal path.
LOCAL_INDEX_DIR = Path(os.environ.get("IR_LOCAL_INDEX_DIR", str(Path.home() / "indexes")))
GCS_BUCKET = os.environ.get("IR_GCS_BUCKET") or None
LAZY_TITLES = os.environ.get("IR_LAZY_TITLES", "0") == "1"
BODY_HIGH_DF_RATIO = float(os.environ.get("IR_BODY_HIGH_DF_RATIO", "0.35"))

_gcs_client = None
_artifact_lock = threading.Lock()
_pagerank = None
_pageviews = None
_titles = None
_titles_loaded = False


def get_bucket():
    global _gcs_client
    if not GCS_BUCKET:
        return None
    if _gcs_client is None:
        from google.cloud import storage
        _gcs_client = storage.Client()
    return _gcs_client.bucket(GCS_BUCKET)


def load_stopwords():
    bucket = get_bucket()
    if bucket is not None:
        try:
            blob = bucket.blob("english_stopwords.txt")
            with blob.open("rt", encoding="utf-8") as f:
                words = {line.strip().lower() for line in f if line.strip()}
            return frozenset(words | CORPUS_STOPWORDS)
        except Exception:
            pass

    local_path = INDEX_DIR / "english_stopwords.txt"
    if local_path.exists():
        words = {line.strip().lower() for line in local_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        return frozenset(words | CORPUS_STOPWORDS)

    try:
        from nltk.corpus import stopwords
        return frozenset(stopwords.words("english")) | CORPUS_STOPWORDS
    except Exception:
        return frozenset(FALLBACK_STOPWORDS | CORPUS_STOPWORDS)


STOPWORDS = load_stopwords()


def tokenize(text):
    raw = [m.group() for m in RE_WORD.finditer(text.lower())]
    filtered = [tok for tok in raw if tok not in STOPWORDS]
    # Keep raw tokens on queries like "the who" so we don't return empty results.
    return filtered or raw


def load_index(subdir, name="index"):
    if GCS_BUCKET:
        return InvertedIndex.read_index(subdir, name, bucket_name=GCS_BUCKET)
    return InvertedIndex.read_index(INDEX_DIR / subdir, name)


def load_pickle(filename):
    bucket = get_bucket()
    if bucket is not None:
        blob = bucket.blob(filename)
        print(f"Loading gs://{GCS_BUCKET}/{filename}...", flush=True)
        with blob.open("rb") as f:
            return pickle.load(f)

    path = INDEX_DIR / filename
    print(f"Loading {path}...", flush=True)
    with open(path, "rb") as f:
        return pickle.load(f)


def read_posting(index, subdir, word):
    locs = index.posting_locs.get(word)
    if not locs:
        return []

    # Use local bin files when all shards for this term are already on disk.
    local_subdir = LOCAL_INDEX_DIR / subdir
    if local_subdir.is_dir() and all((local_subdir / fname).is_file() for fname, _ in locs):
        return index.read_a_posting_list(local_subdir, word, bucket_name=None)

    if GCS_BUCKET:
        return index.read_a_posting_list(subdir, word, bucket_name=GCS_BUCKET)
    return index.read_a_posting_list(INDEX_DIR / subdir, word)


title_index = load_index("title")
anchor_index = load_index("anchor")
body_index = load_index("body")

if GCS_BUCKET or (INDEX_DIR / "body_metadata.pkl").exists():
    meta = load_pickle("body_metadata.pkl")
    N = meta["N"]
    doc_norms = meta["doc_norms"]
    del meta

    if not LAZY_TITLES:
        _titles = load_pickle("titles.pkl")
        _titles_loaded = True
else:
    meta = load_pickle("metadata.pkl")
    N = meta["N"]
    doc_norms = meta["doc_norms"]
    _titles = meta["id_to_title"]
    _titles_loaded = True
    _pagerank = meta.get("pagerank", {})
    _pageviews = meta.get("pageviews", {})
    del meta


def load_artifact(attr_name, filename):
    # Guard lazy loads with a lock so concurrent requests don't double-download pickles.
    global _pagerank, _pageviews, _titles, _titles_loaded
    with _artifact_lock:
        if attr_name == "pagerank":
            if _pagerank is None:
                _pagerank = load_pickle(filename)
            return _pagerank
        if attr_name == "pageviews":
            if _pageviews is None:
                _pageviews = load_pickle(filename)
            return _pageviews
        if attr_name == "titles":
            if not _titles_loaded:
                _titles = load_pickle(filename)
                _titles_loaded = True
            return _titles
    raise ValueError(f"Unknown artifact: {attr_name}")


@lru_cache(maxsize=200_000)
def _cached_title(doc_id):
    titles = load_artifact("titles", "titles.pkl")
    return titles.get(doc_id)


def get_title(doc_id):
    if _titles_loaded and _titles is not None:
        return _titles.get(doc_id)
    return _cached_title(doc_id)


def titles_for_ids(doc_ids):
    results = []
    for doc_id in doc_ids:
        title = get_title(doc_id)
        if title is not None:
            results.append((doc_id, title))
    return results


def binary_rank(query, subdir, index, k=None, tokens=None):
    # Term-overlap count (ignores TF), used for title and anchor matching.
    terms = set(tokens if tokens is not None else tokenize(query))
    df_map = getattr(index, "df", None)
    scores = {}
    for term in terms:
        if df_map is not None and df_map.get(term, 0) <= 0:
            continue
        for doc_id, _tf in read_posting(index, subdir, term):
            scores[doc_id] = scores.get(doc_id, 0) + 1

    # Tie-break by doc_id so results stay deterministic across runs.
    order_key = lambda doc_id: (-scores[doc_id], doc_id)
    if k is None:
        return sorted(scores, key=order_key)
    return nsmallest(k, scores, key=order_key)


def cosine_rank(query, subdir, index, norms, total_docs, k=100, tokens=None, high_df_ratio=None):
    counts = Counter(tokens if tokens is not None else tokenize(query))
    if not counts:
        return []

    terms = [(w, tf, index.df.get(w, 0)) for w, tf in counts.items()]
    terms = [(w, tf, df_w) for w, tf, df_w in terms if df_w > 0]
    if not terms:
        return []

    # Skip super-common terms (>35% of docs) when the query has other words, keeps latency down.
    if high_df_ratio is not None and len(terms) > 1:
        cutoff = high_df_ratio * total_docs
        rare = [item for item in terms if item[2] <= cutoff]
        if rare:
            terms = rare

    dot_scores = {}
    query_norm_sq = 0.0
    for term, q_tf, df_w in terms:
        idf = log2(total_docs / df_w)
        q_weight = q_tf * idf
        if q_weight == 0.0:
            continue
        query_norm_sq += q_weight * q_weight
        # Kept as-is from the tuned build: multiplies by idf again on top of query_weight.
        weight = q_weight * idf
        for doc_id, tf in read_posting(index, subdir, term):
            if tf > 0:
                dot_scores[doc_id] = dot_scores.get(doc_id, 0.0) + weight * tf

    query_norm = sqrt(query_norm_sq)
    if query_norm == 0.0:
        return []

    ranked = []
    for doc_id, score in dot_scores.items():
        doc_norm = norms.get(doc_id, 0.0)
        if doc_norm > 0.0:
            ranked.append((doc_id, score / (query_norm * doc_norm)))
    return nsmallest(k, ranked, key=lambda item: (-item[1], item[0]))


def combined_rank(query):
    tokens = tokenize(query)
    # Pull wider candidate pools per channel before fusing so RRF has enough overlap.
    title_ids = binary_rank(query, "title", title_index, k=250, tokens=tokens)
    body_ids = [
        doc_id
        for doc_id, _ in cosine_rank(
            query, "body", body_index, doc_norms, N,
            k=400, tokens=tokens, high_df_ratio=BODY_HIGH_DF_RATIO,
        )
    ]
    anchor_ids = binary_rank(query, "anchor", anchor_index, k=250, tokens=tokens)

    # Weighted RRF (k=60) from our dev tuning: 0.4 title, 0.4 body, 0.2 anchor.
    rrf = {}
    for ranking, weight in ((title_ids, 0.4), (body_ids, 0.4), (anchor_ids, 0.2)):
        for rank, doc_id in enumerate(ranking, start=1):
            rrf[doc_id] = rrf.get(doc_id, 0.0) + weight / (60 + rank)

    return nsmallest(100, rrf, key=lambda doc_id: (-rrf[doc_id], doc_id))


app = Flask(__name__)
app.config["JSONIFY_PRETTYPRINT_REGULAR"] = False


@app.route("/search")
def search():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    return jsonify(titles_for_ids(combined_rank(query)))


@app.route("/search_body")
def search_body():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    ranked = cosine_rank(query, "body", body_index, doc_norms, N)
    return jsonify(titles_for_ids(doc_id for doc_id, _ in ranked))


@app.route("/search_title")
def search_title():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    return jsonify(titles_for_ids(binary_rank(query, "title", title_index, k=100)))


@app.route("/search_anchor")
def search_anchor():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    return jsonify(titles_for_ids(binary_rank(query, "anchor", anchor_index, k=100)))


def parse_wiki_ids(payload):
    if not isinstance(payload, list):
        return []
    ids = []
    for item in payload:
        try:
            ids.append(int(item))
        except (TypeError, ValueError):
            # Keep positional alignment with the request list on malformed IDs.
            ids.append(-1)
    return ids


@app.route("/get_pagerank", methods=["POST"])
def get_pagerank():
    wiki_ids = parse_wiki_ids(request.get_json(silent=True) or [])
    pr = load_artifact("pagerank", "pagerank.pkl")
    return jsonify([float(pr.get(doc_id, 0.0)) for doc_id in wiki_ids])


@app.route("/get_pageview", methods=["POST"])
def get_pageview():
    wiki_ids = parse_wiki_ids(request.get_json(silent=True) or [])
    pv = load_artifact("pageviews", "pageviews.pkl")
    return jsonify([int(pv.get(doc_id, 0)) for doc_id in wiki_ids])


def run(host="0.0.0.0", port=8080, debug=False, use_reloader=False):
    app.run(host=host, port=port, debug=debug, use_reloader=use_reloader)


if __name__ == "__main__":
    run()
