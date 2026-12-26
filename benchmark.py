import argparse
import json
import statistics
import time
import urllib.parse
import urllib.request


def get_json(base: str, path: str, params: dict | None = None, timeout: float = 120.0):
    url = f"{base.rstrip('/')}{path}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        status = resp.status
        body = resp.read().decode("utf-8")
    elapsed = time.monotonic() - t0
    return status, json.loads(body), elapsed


def post_json(base: str, path: str, payload, timeout: float = 60.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        body = resp.read().decode("utf-8")
    elapsed = time.monotonic() - t0
    return status, json.loads(body), elapsed


def ap_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int = 10) -> float:
    if not relevant_ids:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant_ids), k)


def hm_p5_f1_30(ranked_ids: list[int], relevant_ids: set[int]) -> float:
    if not relevant_ids:
        return 0.0
    p5 = sum(1 for d in ranked_ids[:5] if d in relevant_ids) / 5.0
    tp30 = sum(1 for d in ranked_ids[:30] if d in relevant_ids)
    p30 = tp30 / 30.0
    r30 = tp30 / len(relevant_ids)
    f1_30 = (2 * p30 * r30 / (p30 + r30)) if (p30 + r30) > 0 else 0.0
    return (2 * p5 * f1_30 / (p5 + f1_30)) if (p5 + f1_30) > 0 else 0.0


def parse_queries(path: str) -> list[tuple[str, set[int]]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list):
        items = [
            (row["query"], row.get("relevant") or row.get("results") or row.get("doc_ids") or [])
            for row in raw
        ]
    else:
        raise ValueError("Unsupported queries JSON format")

    parsed = []
    for query, rel in items:
        rel_ids = {int(item[0] if isinstance(item, (list, tuple)) else item) for item in rel}
        parsed.append((str(query), rel_ids))
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Smoke and quality test for search_frontend.py")
    parser.add_argument("--base", default="http://127.0.0.1:8080", help="Server base URL")
    parser.add_argument("--queries", default=None, help="Optional path to queries_train.json")
    parser.add_argument("--query", default="Mount Everest climbing expeditions", help="Smoke query")
    parser.add_argument("--repeat", type=int, default=2, help="Repeat count for basic timing check")
    args = parser.parse_args()

    status, empty_data, dt = get_json(args.base, "/search", {"query": ""})
    assert status == 200 and empty_data == [], f"Empty query failed: {status} {empty_data}"
    print(f"[PASS] GET /search (empty) -> {status} ({dt:.3f}s)")

    for endpoint in ("/search", "/search_body", "/search_title", "/search_anchor"):
        status, rows, dt = get_json(args.base, endpoint, {"query": args.query})
        assert status == 200 and isinstance(rows, list) and len(rows) > 0, f"{endpoint} failed"
        assert isinstance(rows[0], list) and len(rows[0]) == 2, f"Bad item format on {endpoint}: {rows[0]}"
        print(f"[PASS] GET {endpoint} -> {len(rows)} results ({dt:.3f}s), top={rows[0][1]!r}")

    sample_ids = [int(row[0]) for row in rows[:5]]
    for endpoint in ("/get_pagerank", "/get_pageview"):
        status, vals, dt = post_json(args.base, endpoint, sample_ids)
        assert status == 200 and isinstance(vals, list) and len(vals) == len(sample_ids)
        print(f"[PASS] POST {endpoint} -> {vals} ({dt:.3f}s)")

    if args.repeat > 1:
        repeat_times = []
        for i in range(args.repeat):
            status, _, dt = get_json(args.base, "/search", {"query": args.query})
            assert status == 200
            repeat_times.append(dt)
        print(
            f"[INFO] repeat /search x{args.repeat}: "
            f"times={[round(t, 3) for t in repeat_times]} mean={statistics.mean(repeat_times):.3f}s"
        )

    if args.queries:
        items = parse_queries(args.queries)
        latencies, aps, hms = [], [], []
        for query, rel_ids in items:
            status, rows, dt = get_json(args.base, "/search", {"query": query})
            assert status == 200, f"Query failed ({status}): {query}"
            ranked_ids = [int(row[0]) for row in rows]
            latencies.append(dt)
            if rel_ids:
                aps.append(ap_at_k(ranked_ids, rel_ids, k=10))
                hms.append(hm_p5_f1_30(ranked_ids, rel_ids))

        mean_lat = statistics.mean(latencies)
        max_lat = max(latencies)
        line = f"[EVAL] n={len(items)} mean={mean_lat:.3f}s max={max_lat:.3f}s"
        if aps:
            line += f" AP@10={statistics.mean(aps):.4f} HM(P@5,F1@30)={statistics.mean(hms):.4f}"
        print(line)


if __name__ == "__main__":
    main()
