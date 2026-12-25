from collections import Counter
from heapq import nsmallest
from math import log2, sqrt
import os
from pathlib import Path
import pickle
import re

from flask import Flask, jsonify, request
from inverted_index_gcp import InvertedIndex

RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

# Fallback English stopwords so startup never depends on downloading NLTK data
FALLBACK_ENGLISH_STOPWORDS = {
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

CORPUS_STOPWORDS = {
    "category", "references", "also", "external", "links",
    "may", "first", "see", "history", "people", "one", "two",
    "part", "thumb", "including", "second", "following",
    "many", "however", "would", "became",
}

INDEX_DIR = Path(os.environ.get(
    "IR_INDEX_DIR",
    str(Path(__file__).resolve().parent / "sample_indexes"),
))
GCS_BUCKET = os.environ.get("IR_GCS_BUCKET") or None  # e.g. "assiment3-2027-final-indexes"

_STORAGE_CLIENT = None


def get_storage_client():
    global _STORAGE_CLIENT
    if _STORAGE_CLIENT is None:
        from google.cloud import storage
        _STORAGE_CLIENT = storage.Client()
    return _STORAGE_CLIENT


def load_stopwords() -> frozenset[str]:
    if GCS_BUCKET:
        try:
            blob = get_storage_client().bucket(GCS_BUCKET).blob("english_stopwords.txt")
            with blob.open("rt", encoding="utf-8") as f:
                words = {line.strip().lower() for line in f if line.strip()}
            return frozenset(words | CORPUS_STOPWORDS)
        except Exception:
            pass

    bucket_stopwords = INDEX_DIR / "english_stopwords.txt"
    if bucket_stopwords.exists():
        words = {
            line.strip().lower()
            for line in bucket_stopwords.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        return frozenset(words | CORPUS_STOPWORDS)

    try:
        from nltk.corpus import stopwords
        return frozenset(stopwords.words("english")) | CORPUS_STOPWORDS
    except Exception:
        return frozenset(FALLBACK_ENGLISH_STOPWORDS | CORPUS_STOPWORDS)

ALL_STOPWORDS = load_stopwords()


def tokenize(text: str) -> list[str]:
    tokens = [token.group() for token in RE_WORD.finditer(text.lower())]
    return [token for token in tokens if token not in ALL_STOPWORDS]


def read_index_smart(subdir: str, name: str) -> InvertedIndex:
    if GCS_BUCKET:
        return InvertedIndex.read_index(subdir, name, bucket_name=GCS_BUCKET)
    return InvertedIndex.read_index(INDEX_DIR / subdir, name)


def read_posting_smart(index: InvertedIndex, subdir: str, word: str):
    if GCS_BUCKET:
        return index.read_a_posting_list(subdir, word, bucket_name=GCS_BUCKET)
    return index.read_a_posting_list(INDEX_DIR / subdir, word)


def load_pickle_smart(filename: str):
    if GCS_BUCKET:
        blob = get_storage_client().bucket(GCS_BUCKET).blob(filename)
        with blob.open("rb") as f:
            return pickle.load(f)
    with open(INDEX_DIR / filename, "rb") as f:
        return pickle.load(f)


title_index = read_index_smart("title", "index")
anchor_index = read_index_smart("anchor", "index")
body_index = read_index_smart("body", "index")

if GCS_BUCKET or (INDEX_DIR / "body_metadata.pkl").exists():
    metadata = load_pickle_smart("body_metadata.pkl")
    id_to_title = load_pickle_smart("titles.pkl")
    pagerank = load_pickle_smart("pagerank.pkl")
    pageviews = load_pickle_smart("pageviews.pkl")
else:
    metadata = load_pickle_smart("metadata.pkl")
    id_to_title = metadata["id_to_title"]
    pagerank = metadata.get("pagerank", {})
    pageviews = metadata.get("pageviews", {})

N = metadata["N"]
doc_norms = metadata["doc_norms"]


def binary_rank(query, read_posting_list, k=None):
    scores: dict[int, int] = {}
    for token in set(tokenize(query)):
        for doc_id, _tf in read_posting_list(token):
            scores[doc_id] = scores.get(doc_id, 0) + 1
    key = lambda doc_id: (-scores[doc_id], doc_id)
    return sorted(scores, key=key) if k is None else nsmallest(k, scores, key=key)


def cosine_rank(query, read_posting_list, df, doc_norms_map, total_docs, k=100):
    query_counts = Counter(tokenize(query))
    scores: dict[int, float] = {}
    query_norm_sq = 0.0

    for word, qtf in query_counts.items():
        df_w = df.get(word, 0)
        if df_w <= 0:
            continue
        idf = log2(total_docs / df_w)
        query_weight = qtf * idf
        if query_weight == 0:
            continue
        query_norm_sq += query_weight * query_weight
        for doc_id, tf in read_posting_list(word):
            scores[doc_id] = scores.get(doc_id, 0.0) + query_weight * (tf * idf)

    query_norm = sqrt(query_norm_sq)
    if query_norm == 0.0:
        return []

    normed = [
        (doc_id, score / (query_norm * doc_norms_map[doc_id]))
        for doc_id, score in scores.items()
        if doc_norms_map.get(doc_id, 0) > 0
    ]
    return nsmallest(k, normed, key=lambda x: (-x[1], x[0]))


def combined_rank(query):
    title_ids = binary_rank(query, lambda w: read_posting_smart(title_index, "title", w), k=1000)
    body_ids = [
        doc_id for doc_id, _ in cosine_rank(
            query, lambda w: read_posting_smart(body_index, "body", w),
            body_index.df, doc_norms, N, k=1000,
        )
    ]
    anchor_ids = binary_rank(query, lambda w: read_posting_smart(anchor_index, "anchor", w), k=1000)
    scores: dict[int, float] = {}
    for ranking, weight in ((title_ids, 0.4), (body_ids, 0.4), (anchor_ids, 0.2)):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (60 + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:100]


app = Flask(__name__)
app.config["JSONIFY_PRETTYPRINT_REGULAR"] = False


@app.route("/search")
def search():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    ranked_ids = combined_rank(query)
    return jsonify([(doc_id, id_to_title[doc_id]) for doc_id in ranked_ids if doc_id in id_to_title])


@app.route("/search_body")
def search_body():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    ranked_docs = cosine_rank(
        query, lambda w: read_posting_smart(body_index, "body", w),
        body_index.df, doc_norms, N,
    )
    return jsonify([(doc_id, id_to_title[doc_id]) for doc_id, _ in ranked_docs if doc_id in id_to_title])

def _parse_wiki_ids(payload) -> list[int]:
    if not isinstance(payload, list):
        return []
    parsed = []
    for wiki_id in payload:
        try:
            parsed.append(int(wiki_id))
        except (TypeError, ValueError):
            parsed.append(-1)
    return parsed


@app.route("/search_title")
def search_title():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    ranked_ids = binary_rank(query, lambda w: read_posting_smart(title_index, "title", w), k=100)
    return jsonify([(doc_id, id_to_title[doc_id]) for doc_id in ranked_ids if doc_id in id_to_title])


@app.route("/search_anchor")
def search_anchor():
    query = request.args.get("query", "")
    if not query:
        return jsonify([])
    ranked_ids = binary_rank(query, lambda w: read_posting_smart(anchor_index, "anchor", w), k=100)
    return jsonify([(doc_id, id_to_title[doc_id]) for doc_id in ranked_ids if doc_id in id_to_title])


@app.route("/get_pagerank", methods=["POST"])
def get_pagerank():
    wiki_ids = _parse_wiki_ids(request.get_json(silent=True) or [])
    return jsonify([float(pagerank.get(wiki_id, 0.0)) for wiki_id in wiki_ids])


@app.route("/get_pageview", methods=["POST"])
def get_pageview():
    wiki_ids = _parse_wiki_ids(request.get_json(silent=True) or [])
    return jsonify([int(pageviews.get(wiki_id, 0)) for wiki_id in wiki_ids])


def run(host="0.0.0.0", port=8080, debug=False, use_reloader=False):
    app.run(host=host, port=port, debug=debug, use_reloader=use_reloader)


if __name__ == "__main__":
    run()
