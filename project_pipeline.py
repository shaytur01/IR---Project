"""Offline data preparation, loading and evaluation for the IR final project.

Use with the course's unchanged inverted_index_gcp.py and our search_frontend.py.
Importing this file does not download data, build indexes or start Flask.
"""
import argparse
import bz2
import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from itertools import groupby
from pathlib import Path
from time import perf_counter

from inverted_index_gcp import InvertedIndex, MultiFileReader, TUPLE_SIZE
import search_frontend as se

NUM_BUCKETS = 124
PAGEVIEWS_URL = (
    "https://dumps.wikimedia.org/other/pageview_complete/monthly/2021/2021-08/"
    "pageviews-202108-user.bz2"
)
# Reuse the body index and PageRank produced in Assignment 3.
BODY_PREFIX = "postings_gcp"
PAGERANK_PREFIX = "pr/"
OUTPUT_PREFIX = "ir_project/v1"


def save_pickle(obj, path):
    """Write atomically, so an interrupted run cannot appear complete."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as file:
        pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def load_pickle(path):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def token2bucket_id(token):
    # Same hash partitioning as Assignment 3.
    value = hashlib.blake2b(token.encode("utf-8"), digest_size=5).hexdigest()
    return int(value, 16) % NUM_BUCKETS


def normalize_locations(index):
    # The staff writer stores paths including the original directory.
    # Our local indexes keep all binary files in the corresponding field folder.
    for token, locations in index.posting_locs.items():
        index.posting_locs[token] = [
            (Path(name).name, offset) for name, offset in locations
        ]
    return index


def read_index(folder):
    from inverted_index_gcp import BLOCK_SIZE

    folder = Path(folder)

    index = normalize_locations(
        InvertedIndex.read_index(str(folder), "index")
    )

    # Validate only the downloaded body index
    if folder.name != "body":
        return index

    if not (folder / ".complete").exists():
        return index

    file_sizes = {}

    for file in folder.glob("*.bin"):
        file_sizes[file.name] = file.stat().st_size

    invalid_terms = []

    # Check whether each posting list has enough bytes
    for token, locations in index.posting_locs.items():
        remaining = index.df[token] * TUPLE_SIZE
        valid = True

        for filename, offset in locations:
            if filename not in file_sizes:
                raise FileNotFoundError(filename)

            if offset < 0 or offset >= BLOCK_SIZE:
                valid = False
                break

            required = min(remaining, BLOCK_SIZE - offset)

            if file_sizes[filename] - offset < required:
                valid = False
                break

            remaining -= required

        if not valid or remaining != 0:
            invalid_terms.append(token)

    # Remove incomplete posting lists
    for token in invalid_terms:
        index.df.pop(token, None)
        index.posting_locs.pop(token, None)
        index.term_total.pop(token, None)

    print("Invalid body terms removed:", len(invalid_terms))

    return index


def download_blob(bucket, name, destination):
    """Transfer one existing GCS object to a local file."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    blob = bucket.get_blob(name)
    if blob is None:
        raise FileNotFoundError(name)
    if destination.exists() and destination.stat().st_size == blob.size:
        return
    temp = destination.with_suffix(destination.suffix + ".part")
    blob.download_to_filename(str(temp))
    if temp.stat().st_size != blob.size:
        raise IOError(f"Incomplete download: {name}")
    temp.replace(destination)


def download_body(bucket, root):
    """Get the existing body index and every binary file it references."""
    folder = Path(root) / "body"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / ".complete").exists():
        print("Body index is ready.")
        return

    download_blob(bucket, f"{BODY_PREFIX}/index.pkl", folder / "index.pkl")
    index = read_index(folder)
    names = set()
    for locations in index.posting_locs.values():
        for name, _ in locations:
            names.add(name)

    if not names:
        raise ValueError("The existing body index has no postings.")
    print(f"Downloading {len(names)} body files (existing Assignment 3 index).")

    def fetch(name):
        download_blob(bucket, f"{BODY_PREFIX}/{name}", folder / name)

    # Parallel downloading only; no new cloud resources are created.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(fetch, sorted(names)), 1):
            if i % 250 == 0:
                print(f"  {i}/{len(names)} files", flush=True)
    (folder / ".complete").touch()


def iter_documents(bucket, paths):
    """Read only IDs, titles and anchor texts, not the large body column."""
    import pyarrow.parquet as pq

    for i, path in enumerate(sorted(paths), 1):
        print(f"Reading source {i}/{len(paths)}: {path}", flush=True)
        # GCS Blob.open supports random reads needed by Parquet.
        with bucket.blob(path).open("rb") as file:
            parquet_file = pq.ParquetFile(file)
            columns = ["id", "title", "anchor_text"]
            for batch in parquet_file.iter_batches(batch_size=2048, columns=columns):
                for row in batch.to_pylist():
                    yield row


def write_partition(files, token, doc_id, tf):
    bucket_id = token2bucket_id(token)
    files[bucket_id].write(f"{token}\t{doc_id}\t{tf}\n")


def anchor_pair(link):
    """Assignment 3 defines links as pairs (destination ID, anchor string)."""
    if isinstance(link, dict):
        # Arrow converts a struct to a dictionary in its schema field order.
        values = list(link.values())
    else:
        values = list(link)

    if len(values) != 2:
        raise ValueError(f"Unexpected anchor_text structure: {link!r}")
    target_id, anchor_text = values
    if target_id is None or anchor_text is None:
        return None
    if not isinstance(anchor_text, str):
        raise ValueError(f"Unexpected anchor_text value: {link!r}")
    return int(target_id), anchor_text


def partition_fields(documents, work_dir):
    """One corpus scan for titles, title postings and incoming anchor postings."""
    titles = {}
    with ExitStack() as stack:
        title_files = []
        anchor_files = []
        for i in range(NUM_BUCKETS):
            title_path = work_dir / f"title_{i:03}.tsv"
            anchor_path = work_dir / f"anchor_{i:03}.tsv"
            title_files.append(stack.enter_context(title_path.open("w", encoding="utf-8")))
            anchor_files.append(stack.enter_context(anchor_path.open("w", encoding="utf-8")))

        for row in documents:
            doc_id = int(row["id"])
            title = row["title"]
            if not isinstance(title, str):
                raise ValueError(f"Missing title for {doc_id}")
            if doc_id in titles:
                raise ValueError(f"Duplicate article ID in source data: {doc_id}")
            titles[doc_id] = title

            # Same tokenization as the search frontend.
            for token, tf in Counter(se.tokenize(title)).items():
                write_partition(title_files, token, doc_id, tf)

            # De-duplicate target/term pairs within one source article.
            # The final external sort also removes duplicates across sources.
            anchor_matches = set()
            for link in row["anchor_text"] or []:
                if link is None:
                    continue
                pair = anchor_pair(link)
                if pair is None:
                    continue
                target_id, anchor_text = pair
                for token in set(se.tokenize(anchor_text)):
                    anchor_matches.add((token, target_id))

            for token, target_id in anchor_matches:
                write_partition(anchor_files, token, target_id, 1)

            if len(titles) % 250000 == 0:
                print(f"  {len(titles):,} articles processed", flush=True)
    return titles


def sorted_rows(path):
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            token, doc_id, tf = line.rstrip("\n").split("\t")
            yield token, int(doc_id), int(tf)


def write_field_index(work_dir, folder, field, titles):
    """Sort one bucket at a time, then use the original staff binary writer."""
    folder.mkdir(parents=True, exist_ok=True)
    index = InvertedIndex()
    env = os.environ.copy()
    env["LC_ALL"] = "C"

    for bucket_id in range(NUM_BUCKETS):
        source = work_dir / f"{field}_{bucket_id:03}.tsv"
        ordered = source.with_suffix(".sorted")
        command = [
            "sort", "-T", str(work_dir), "-S", "128M",
            "-t", "\t", "-k1,1", "-k2,2n",
            "-o", str(ordered), str(source)
        ]
        # Binary anchor ranking needs each distinct (term, target) only once.
        if field == "anchor":
            command.insert(1, "-u")
        subprocess.run(command, env=env, check=True)

        def posting_lists():
            for token, rows in groupby(sorted_rows(ordered), key=lambda row: row[0]):
                postings = []
                total_tf = 0
                for _, doc_id, tf in rows:
                    # Do not index outgoing links to pages outside this corpus.
                    if doc_id not in titles:
                        continue
                    postings.append((doc_id, tf))
                    total_tf += tf
                if postings:
                    index.df[token] = len(postings)
                    index.term_total[token] = total_tf
                    yield token, postings

        InvertedIndex.write_a_posting_list(
            (bucket_id, posting_lists()), str(folder)
        )
        locs_file = folder / f"{bucket_id}_posting_locs.pickle"
        locations = load_pickle(locs_file)
        for token, locs in locations.items():
            index.posting_locs[token] = [(Path(name).name, offset) for name, offset in locs]
        # The global index.pkl contains all locations; these are temporary.
        locs_file.unlink()
        ordered.unlink()

        if (bucket_id + 1) % 10 == 0 or bucket_id + 1 == NUM_BUCKETS:
            print(f"  {field}: {bucket_id + 1}/{NUM_BUCKETS} buckets", flush=True)

    index.write_index(str(folder), "index")
    print(f"{field} index: {len(index.df):,} terms")


def build_fields(bucket, paths, root, expected_docs=6348910):
    """Build titles and anchor index; do not run on the full corpus until ready."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "fields"
    if (folder / ".complete").exists():
        print("Title and anchor indexes are ready.")
        return

    # Keep completed checkpoints on the local runtime. An interruption during
    # the initial scan requires restarting that scan, but a completed scan
    # need not be repeated if sorting/index writing fails.
    work_dir = root / "fields_in_progress"
    if (work_dir / ".complete").exists():
        work_dir.rename(folder)
        print("Recovered completed title and anchor indexes.")
        return

    scan_marker = work_dir / ".scan_complete"
    if not scan_marker.exists():
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir()
        partition_dir = work_dir / "partitions"
        partition_dir.mkdir()
        free_gb = shutil.disk_usage(root).free / (1024 ** 3)
        print(f"Local free disk before scanning: {free_gb:.1f} GiB")
        titles = partition_fields(iter_documents(bucket, paths), partition_dir)
        if not titles or (expected_docs is not None and len(titles) != expected_docs):
            raise ValueError(
                f"Found {len(titles):,} documents; expected {expected_docs}. "
                "Verify the source paths before building a production index."
            )
        save_pickle(titles, work_dir / "titles.pkl")
        scan_marker.touch()
    else:
        print("Resuming from completed corpus scan.")
        titles = load_pickle(work_dir / "titles.pkl")
        partition_dir = work_dir / "partitions"

    for field in ["title", "anchor"]:
        marker = work_dir / f".{field}_complete"
        field_dir = work_dir / field
        if not marker.exists():
            # Keep the raw partitions until the whole field is written.
            if field_dir.exists():
                shutil.rmtree(field_dir)
            print(f"Writing {field} index.")
            write_field_index(partition_dir, field_dir, field, titles)
            marker.touch()
        # Delete only the now-redundant temporary partitions for this field.
        for path in partition_dir.glob(f"{field}_*"):
            path.unlink()

    if partition_dir.exists():
        partition_dir.rmdir()
    (work_dir / ".complete").touch()
    if folder.exists():
        raise FileExistsError(folder)
    work_dir.rename(folder)
    print(f"Finished both fields for {len(titles):,} documents.")


def build_body_norms(root):
    """Compute ||d|| for every document with TF-IDF across the existing index."""
    import numpy as np

    root = Path(root)
    output = root / "norms.pkl"
    if output.exists():
        print("Body norms are ready.")
        return

    titles = load_pickle(root / "fields" / "titles.pkl")
    num_docs = len(titles)
    doc_ids = np.array(sorted(titles), dtype=np.uint32)
    del titles
    squared = np.zeros(num_docs, dtype=np.float64)
    body_dir = root / "body"
    body = read_index(body_dir)
    dtype = np.dtype([("id", ">u4"), ("tf", ">u2")])

    # Read posting lists in disk order rather than random order.
    terms = sorted(body.posting_locs, key=lambda token: body.posting_locs[token][0])
    # Reopen the course reader periodically to bound simultaneously open files.
    for start in range(0, len(terms), 16):
        with closing(MultiFileReader(str(body_dir))) as reader:
            for token in terms[start:start + 16]:
                df = body.df[token]
                if not 0 < df <= num_docs:
                    raise ValueError(f"Unexpected df for {token}: {df}")
                data = reader.read(body.posting_locs[token], df * TUPLE_SIZE)
                if len(data) != df * TUPLE_SIZE:
                    raise IOError(f"Incomplete body posting list: {token}")
                records = np.frombuffer(data, dtype=dtype)
                positions = np.searchsorted(doc_ids, records["id"])

                # All posting IDs must belong to the same Wikipedia corpus.
                if np.any(positions >= num_docs):
                    raise ValueError("Body index and titles do not use the same corpus.")
                if np.any(doc_ids[positions] != records["id"]):
                    raise ValueError("Body index contains an ID missing from the titles.")
                idf = math.log10(num_docs / df)
                weights = records["tf"].astype(np.float64) * idf
                np.add.at(squared, positions, weights ** 2)

        if start % 16000 == 0:
            print(f"  Norms: {start:,}/{len(terms):,} terms", flush=True)

    # Keep the dictionary interface expected by search_frontend.py.
    norms = {}
    for doc_id, norm in zip(doc_ids, np.sqrt(squared)):
        norms[int(doc_id)] = float(norm)
    save_pickle(norms, output)
    print(f"Saved {len(norms):,} document norms.")


def load_pagerank(bucket, root):
    """Reuse the GraphFrames PageRank output from Assignment 3."""
    root = Path(root)
    output = root / "pagerank.pkl"
    if output.exists():
        print("PageRank is ready.")
        return
    scores = {}
    blobs = list(bucket.list_blobs(prefix=PAGERANK_PREFIX))
    parts = [blob for blob in blobs if blob.name.endswith(".csv.gz")]
    if not parts:
        raise FileNotFoundError("No .csv.gz PageRank files under pr/")
    for blob in parts:
        print("Reading PageRank:", blob.name)
        with blob.open("rb") as source:
            with gzip.open(source, "rt", encoding="utf-8") as file:
                for doc_id, score in csv.reader(file):
                    scores[int(doc_id)] = float(score)
    if not scores:
        raise ValueError("Empty PageRank output.")
    save_pickle(scores, output)
    print(f"Saved {len(scores):,} PageRank scores.")


def parse_pageviews(path):
    """Assignment 1: English Wikipedia, August 2021, user traffic only."""
    views = Counter()
    with bz2.open(path, "rb") as file:
        for line in file:
            if not line.startswith(b"en.wikipedia"):
                continue
            parts = line.split()
            if len(parts) >= 5 and parts[2].isdigit() and parts[4].isdigit():
                views[int(parts[2])] += int(parts[4])
    return views


def build_pageviews(root):
    root = Path(root)
    output = root / "pageviews.pkl"
    if output.exists():
        print("Pageviews are ready.")
        return

    archive = root / "pageviews-202108-user.bz2"
    # wget checks the transfer result; resume an interrupted download.
    subprocess.run(["wget", "-c", "-O", str(archive), PAGEVIEWS_URL], check=True)
    print("Aggregating English Wikipedia pageviews.", flush=True)
    views = parse_pageviews(archive)
    if not views:
        raise ValueError("No English Wikipedia pageview counts were found.")
    save_pickle(views, output)
    archive.unlink()
    print(f"Saved {len(views):,} pageview counts.")


def configure(root):
    """Load every index and auxiliary mapping exactly once, before Flask starts."""
    root = Path(root).resolve()
    for folder in ["body", "fields"]:
        if not (root / folder / ".complete").exists():
            raise FileNotFoundError(f"Stage not complete: {folder}")

    fields = root / "fields"
    titles = load_pickle(fields / "titles.pkl")
    se.configure_search(
        titles=titles,
        body=read_index(root / "body"),
        norms=load_pickle(root / "norms.pkl"),
        num_docs=len(titles),
        body_dir=str(root / "body"),
        title=read_index(fields / "title"),
        title_dir=str(fields / "title"),
        anchor=read_index(fields / "anchor"),
        anchor_dir=str(fields / "anchor"),
        pagerank=load_pickle(root / "pagerank.pkl"),
        pageviews=load_pickle(root / "pageviews.pkl"),
    )
    print(f"Search engine loaded for {len(titles):,} documents.")


def publish_data(bucket, root, prefix=OUTPUT_PREFIX):
    """Optional: save derived data to an independent GCS folder after building.

    Does not upload raw Wikipedia, and does not change bucket access permissions.
    The already existing body index remains under postings_gcp/.
    """
    root = Path(root)
    files = []
    for path in (root / "fields").rglob("*"):
        if path.is_file() and not path.name.startswith("."):
            files.append(path)
    for name in ["norms.pkl", "pagerank.pkl", "pageviews.pkl"]:
        files.append(root / name)

    if not (root / "fields" / ".complete").exists():
        raise FileNotFoundError("Fields stage is not complete.")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)

    # Do not overwrite an already published version accidentally.
    if bucket.get_blob(f"{prefix}/manifest.json") is not None:
        raise FileExistsError(f"Already published: {prefix}. Choose a new version.")
    manifest = {
        "body_prefix": BODY_PREFIX,
        "files": {path.relative_to(root).as_posix(): path.stat().st_size for path in files}
    }

    def upload(path):
        name = f"{prefix}/{path.relative_to(root).as_posix()}"
        bucket.blob(name).upload_from_filename(str(path))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(upload, files), 1):
            if i % 100 == 0:
                print(f"  Uploaded {i}/{len(files)} files", flush=True)
    # This is a completion marker: upload only after all files succeed.
    bucket.blob(f"{prefix}/manifest.json").upload_from_string(
        json.dumps(manifest), content_type="application/json"
    )
    print(f"Published data at gs://{bucket.name}/{prefix}")


def restore_data(bucket, root, prefix=OUTPUT_PREFIX):
    """Download published data on the deployment VM (not at query time)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_blob = bucket.get_blob(f"{prefix}/manifest.json")
    if manifest_blob is None:
        raise FileNotFoundError("No completed published data version.")
    manifest = json.loads(manifest_blob.download_as_bytes())
    if manifest["body_prefix"] != BODY_PREFIX:
        raise ValueError("Unexpected body index prefix.")
    files = manifest["files"]

    def fetch(relative_path):
        destination = root / relative_path
        download_blob(bucket, f"{prefix}/{relative_path}", destination)
        if destination.stat().st_size != files[relative_path]:
            raise IOError(f"File size mismatch: {relative_path}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(fetch, files), 1):
            if i % 100 == 0:
                print(f"  Restored {i}/{len(files)} files", flush=True)
    (root / "fields" / ".complete").touch()
    download_body(bucket, root)


# Evaluation formulas copied from the course notebook.
def average_precision(true_list, predicted_list, k=10):
    true_set = set(true_list)
    precisions = []
    for i, doc_id in enumerate(predicted_list[:k]):
        if doc_id in true_set:
            precisions.append((len(precisions) + 1) / (i + 1))
    if not precisions:
        return 0.0
    return round(sum(precisions) / len(precisions), 3)


def precision_at_k(true_list, predicted_list, k):
    predicted = predicted_list[:k]
    if not predicted:
        return 0.0
    relevant = set(true_list)
    hits = sum(doc_id in relevant for doc_id in predicted)
    return round(hits / len(predicted), 3)


def recall_at_k(true_list, predicted_list, k):
    relevant = set(true_list)
    if not relevant:
        return 1.0
    hits = sum(doc_id in relevant for doc_id in predicted_list[:k])
    return round(hits / len(relevant), 3)


def harmonic_mean(a, b):
    if a == 0.0 or b == 0.0:
        return 0.0
    return round(2.0 / (1.0 / a + 1.0 / b), 3)


def results_quality(true_list, predicted_list):
    p5 = precision_at_k(true_list, predicted_list, 5)
    p30 = precision_at_k(true_list, predicted_list, 30)
    r30 = recall_at_k(true_list, predicted_list, 30)
    f1_30 = harmonic_mean(p30, r30)
    return harmonic_mean(p5, f1_30)


def evaluate_experiments(queries_file, output_dir):
    """Compare ranking variants without caching results.

    Run after configure(). Use a fixed 20/10 train/validation split.
    The final held-out test set is only available to course staff.
    """
    import pandas as pd

    with open(queries_file, encoding="utf-8") as file:
        queries = json.load(file)
    names = list(queries)
    random.Random(42).shuffle(names)
    split = len(names) * 2 // 3
    variants = {
        "body_only": (1.0, 0.0, 0.0),
        "body_title": (0.70, 0.30, 0.0),
        "all_fields": (0.55, 0.30, 0.15),
        "title_heavy": (0.35, 0.50, 0.15),
        "anchor_heavy": (0.40, 0.25, 0.35)
    }
    original = (se.BODY_WEIGHT, se.TITLE_WEIGHT, se.ANCHOR_WEIGHT)
    rows = []
    client = se.app.test_client()
    try:
        # Choose weights on train only; evaluate the chosen variant on holdout.
        for name, weights in variants.items():
            se.BODY_WEIGHT, se.TITLE_WEIGHT, se.ANCHOR_WEIGHT = weights
            print("Evaluating:", name, flush=True)
            for query in names[:split]:
                rows.append(evaluate_query(client, name, "train", query, queries[query]))

        train_results = pd.DataFrame(rows)
        best = train_results.groupby("version")["quality"].mean().idxmax()
        se.BODY_WEIGHT, se.TITLE_WEIGHT, se.ANCHOR_WEIGHT = variants[best]
        for query in names[split:]:
            rows.append(evaluate_query(client, best, "validation", query, queries[query]))

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results = pd.DataFrame(rows)
        results.to_csv(output_dir / "evaluation_details.csv", index=False)
        summary = results.groupby(["split", "version"])[
            ["ap10", "quality", "seconds"]
        ].mean()
        summary.to_csv(output_dir / "evaluation_summary.csv")
        print(summary)
        print("Best on train:", best, variants[best])
        if (results["seconds"] > 35).any():
            print("WARNING: At least one local query exceeded 35 seconds.")
        return summary, variants[best]
    finally:
        # Do not silently change the production ranking weights.
        se.BODY_WEIGHT, se.TITLE_WEIGHT, se.ANCHOR_WEIGHT = original


def plot_experiments(output_dir):
    """Create the two comparison charts required in the report."""
    import matplotlib.pyplot as plt
    import pandas as pd

    output_dir = Path(output_dir)
    summary = pd.read_csv(output_dir / "evaluation_summary.csv")
    train = summary[summary["split"] == "train"].set_index("version")

    for metric, ylabel, filename in [
        ("quality", "Mean results quality", "quality.png"),
        ("seconds", "Mean retrieval time (seconds)", "retrieval_time.png"),
    ]:
        ax = train[metric].plot.bar(figsize=(9, 5), rot=20)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Ranking version")
        ax.set_ylim(bottom=0)
        if metric == "quality":
            ax.set_ylim(0, 1)
        ax.figure.tight_layout()
        ax.figure.savefig(output_dir / filename, dpi=160)
        plt.close(ax.figure)


def evaluate_query(client, version, split, query, true_ids):
    start = perf_counter()
    response = client.get("/search", query_string={"query": query})
    seconds = perf_counter() - start
    if response.status_code != 200:
        raise RuntimeError(f"Search failed for {query!r}: {response.status_code}")
    result = response.get_json()
    predicted_ids = [str(doc_id) for doc_id, _ in result]
    true_ids = [str(doc_id) for doc_id in true_ids]
    return {
        "version": version,
        "split": split,
        "query": query,
        "seconds": seconds,
        "ap10": average_precision(true_ids, predicted_ids),
        "quality": results_quality(true_ids, predicted_ids),
        "results": json.dumps(result, ensure_ascii=False),
    }


def serve(root, port):
    configure(root)
    se.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["restore", "serve"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--bucket")
    parser.add_argument("--project")
    parser.add_argument("--prefix", default=OUTPUT_PREFIX)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if args.action == "restore":
        if not args.bucket:
            parser.error("--bucket is required for restore")
        from google.cloud import storage
        bucket = storage.Client(project=args.project).bucket(args.bucket)
        restore_data(bucket, args.root, args.prefix)
    else:
        serve(args.root, args.port)
