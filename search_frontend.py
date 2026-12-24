"""Wikipedia search API for the course frontend.

After loading the local indexes and mappings in Colab, call this BEFORE
starting the Flask process (and after each importlib.reload):

    se.configure_search(
        titles=id_to_title,
        body=body_index,
        norms=body_doc_norms,
        num_docs=NUM_DOCS,
        body_dir=BODY_INDEX_BASE_DIR,
        title=title_index,
        title_dir=TITLE_INDEX_BASE_DIR,
        anchor=anchor_index,
        anchor_dir=ANCHOR_INDEX_BASE_DIR,
        pagerank=pagerank_scores,
        pageviews=wid2pv,
    )

Omit optional fields that are not ready. For example, if posting_locs
contains "postings_gcp/0_000.bin", body_dir is the parent of postings_gcp.
For standalone deployment call configure_search in the server process
before app.run. No data files are downloaded by this module.
"""

from flask import Flask, request, jsonify
import re
from nltk.corpus import stopwords
import math
import heapq
import numpy as np
from collections import Counter
from contextlib import closing
from struct import Struct

POSTING = Struct(">IH")

english_stopwords = frozenset(stopwords.words('english'))

corpus_stopwords = [
    "category", "references", "also", "external", "links",
    "may", "first", "see", "history", "people", "one", "two",
    "part", "thumb", "including", "second", "following",
    "many", "however", "would", "became"
]

all_stopwords = english_stopwords.union(corpus_stopwords)

RE_WORD = re.compile(r"[\#\@\w](['\-]?\w){2,24}", re.UNICODE)


def tokenize(text):
    """Tokenize text and remove stopwords."""

    text = text.lower()
    tokens = []

    # Extract words using the staff-provided regular expression
    for match in RE_WORD.finditer(text):
        token = match.group()

        # Exclude stopwords from the token list
        if token not in all_stopwords:
            tokens.append(token)

    return tokens


# Stage 1: score all matching documents using text relevance.
BODY_WEIGHT = 0.40
TITLE_WEIGHT = 0.25
ANCHOR_WEIGHT = 0.35

# Stage 2: rerank only the top text matches returned by /search.
# Set both to zero to reproduce text-only experiments.
PR_WEIGHT = 0.10
PV_WEIGHT = 0.10
MAX_RESULTS = 100
# Start in equivalence mode. Change only after comparing on the real corpus.
CANDIDATE_LIMIT = 100
USE_TITLE_SIGNALS = False

# Initialize once before starting Flask. IDs in these mappings are integers.
body_index = None
title_index = None
anchor_index = None
BODY_INDEX_BASE_DIR = "."
TITLE_INDEX_BASE_DIR = "."
ANCHOR_INDEX_BASE_DIR = "."
NUM_DOCS = 0
body_doc_norms = {}
id_to_title = {}
pagerank_scores = None
wid2pv = None


def configure_search(*, titles, body, norms, num_docs, body_dir=".",
                     title=None, title_dir=".", anchor=None, anchor_dir=".",
                     pagerank=None, pageviews=None):
    """Attach loaded indexes and mappings before starting the server.

    Pass local base directories relative to which posting_locs resolve.
    The norms must use raw TF * log10(N / df) across the full body index.
    Title and anchor indexes can be added as they become available.
    """
    global body_index, title_index, anchor_index, NUM_DOCS
    global BODY_INDEX_BASE_DIR, TITLE_INDEX_BASE_DIR, ANCHOR_INDEX_BASE_DIR
    global body_doc_norms, id_to_title, pagerank_scores, wid2pv

    if num_docs <= 0 or body is None or not titles or not norms:
        raise ValueError("Supply a body index, document count, titles and body norms.")

    NUM_DOCS = num_docs
    id_to_title = titles
    body_doc_norms = norms
    body_index = body
    title_index = title
    anchor_index = anchor
    BODY_INDEX_BASE_DIR = body_dir
    TITLE_INDEX_BASE_DIR = title_dir
    ANCHOR_INDEX_BASE_DIR = anchor_dir
    pagerank_scores = pagerank
    wid2pv = pageviews
    prepare_arrays()


def iter_postings(index, base_dir, token):
    """Decode local postings lazily, using the course index's six-byte format."""
    # Other index implementations can use their standard reading method.
    if not hasattr(index, "posting_locs"):
        return index.read_a_posting_list(base_dir, token)

    locations = index.posting_locs.get(token)
    if not locations:
        return ()

    from inverted_index_gcp import MultiFileReader

    # The course writer stores a big-endian uint32 ID and uint16 frequency.
    # Keep the binary buffer, without allocating a list of Python tuples.
    size = index.df[token] * POSTING.size
    with closing(MultiFileReader(base_dir)) as reader:
        data = reader.read(locations, size)

    if len(data) != size:
        raise IOError(f"Incomplete posting list for {token!r}")

    return POSTING.iter_unpack(data)


def add_binary_scores(scores, terms, index, base_dir, points):
    """Add one contribution per distinct matching term and target page."""
    for token in terms:
        postings = iter_postings(index, base_dir, token)
        for doc_id, _ in postings:
            scores[doc_id] = scores.get(doc_id, 0.0) + points


def binary_rank(query, index, base_dir):
    """Return every matching title or anchor, ordered by distinct matches."""
    terms = set(tokenize(query))
    scores = {}
    add_binary_scores(scores, terms, index, base_dir, 1)

    def ranking_key(doc_id):
        return -scores[doc_id], doc_id

    ranked_docs = sorted(scores, key=ranking_key)
    results = []
    for doc_id in ranked_docs:
        if doc_id in id_to_title:
            results.append((str(doc_id), id_to_title[doc_id]))

    return results


def tfidf_weight(tf, df, num_docs):
    """Calculate the TF-IDF weight of a term."""
    if tf <= 0 or df <= 0:
        return 0.0

    idf = math.log10(num_docs / df)
    return tf * idf


def body_cosine_scores(query_tf):
    """Compute cosine scores for /search_body and /search in one pass per term."""
    scores = {}
    query_norm_squared = 0.0

    for token, frequency in query_tf.items():
        df = body_index.df.get(token, 0)
        if df == 0:
            continue

        # All postings for this token share the same IDF.
        idf = tfidf_weight(1, df, NUM_DOCS)
        if idf == 0:
            continue

        query_weight = frequency * idf
        query_norm_squared += query_weight ** 2
        factor = query_weight * idf

        postings = iter_postings(body_index, BODY_INDEX_BASE_DIR, token)
        for doc_id, doc_tf in postings:
            scores[doc_id] = scores.get(doc_id, 0.0) + doc_tf * factor

    if not scores:
        return scores

    # Replace each dot product in place to avoid a second large dictionary.
    query_norm = math.sqrt(query_norm_squared)
    if query_norm == 0:
        return {}

    for doc_id, numerator in scores.items():
        doc_norm = body_doc_norms.get(doc_id, 0.0)
        if doc_norm > 0:
            scores[doc_id] = numerator / (query_norm * doc_norm)
        else:
            scores[doc_id] = 0.0

    return scores


def heap_top_results(scores):
    """Keep at most 100 valid results, breaking score ties by smaller ID."""
    def valid_candidates():
        for doc_id, score in scores.items():
            if score > 0 and doc_id in id_to_title:
                yield score, -doc_id

    best = heapq.nlargest(MAX_RESULTS, valid_candidates())
    results = []
    for score, negative_id in best:
        doc_id = -negative_id
        results.append((str(doc_id), id_to_title[doc_id]))

    return results


def top_results(scores):
    """Select the best valid documents by score, then by smaller ID."""
    k = MAX_RESULTS
    count = len(scores)
    if count <= k:
        return heap_top_results(scores)

    # The keys and values follow the same dictionary iteration order.
    ids = np.fromiter(scores.keys(), dtype=np.int64, count=count)
    values = np.fromiter(scores.values(), dtype=np.float64, count=count)

    # Find the cutoff without sorting all candidates.
    threshold = np.partition(values, count - k)[count - k]
    if threshold <= 0:
        selected = np.flatnonzero(values > 0)
    else:
        above = np.flatnonzero(values > threshold)
        tied = np.flatnonzero(values == threshold)
        remaining = k - len(above)

        # At the cutoff, keep the smallest IDs among tied candidates.
        if len(tied) > remaining:
            positions = np.argpartition(ids[tied], remaining - 1)
            tied = tied[positions[:remaining]]
        selected = np.concatenate((above, tied))

    # Sort only the selected results. A missing title may require backfilling.
    order = np.lexsort((ids[selected], -values[selected]))
    results = []
    for position in selected[order]:
        doc_id = int(ids[position])
        if doc_id not in id_to_title:
            return heap_top_results(scores)
        results.append((str(doc_id), id_to_title[doc_id]))
    return results


# The two arrays are document metadata, never answers to past queries.
# They are built once by configure_search and shared read-only across searches.
POSTING_DTYPE = np.dtype([("id", ">u4"), ("tf", ">u2")])
_doc_ids = None
_norms = None


def prepare_arrays():
    """Map sparse Wikipedia IDs to consecutive positions, sorted by ID."""
    global _doc_ids, _norms
    ids = np.fromiter(id_to_title, dtype=np.int64, count=len(id_to_title))
    ids.sort()

    # A document without a norm can still match in title or anchor.
    def iter_norms():
        for doc_id in ids:
            yield body_doc_norms.get(int(doc_id), 0.0)

    norms = np.fromiter(iter_norms(), dtype=np.float64, count=len(ids))
    _doc_ids = ids
    _norms = norms


def read_records(index, directory, token):
    """Read one list in the staff six-byte posting format, without Python tuples."""
    if not hasattr(index, "posting_locs"):
        postings = index.read_a_posting_list(directory, token)
        return np.fromiter(postings, dtype=POSTING_DTYPE)

    locations = index.posting_locs.get(token)
    if not locations:
        return np.empty(0, dtype=POSTING_DTYPE)

    from inverted_index_gcp import MultiFileReader
    size = index.df[token] * POSTING_DTYPE.itemsize
    with closing(MultiFileReader(directory)) as reader:
        data = reader.read(locations, size)
    if len(data) != size:
        raise IOError(f"Incomplete posting list for {token!r}")
    return np.frombuffer(data, dtype=POSTING_DTYPE)


def posting_positions(index, directory, token):
    """Skip links to pages outside the corpus, without mixing up nearby IDs."""
    records = read_records(index, directory, token)
    ids = records["id"]
    positions = np.searchsorted(_doc_ids, ids)
    if len(positions) == 0:
        return positions, records

    valid = positions < len(_doc_ids)
    if not valid.all():
        positions = positions[valid]
        records = records[valid]
    matches = _doc_ids[positions] == records["id"]
    if not matches.all():
        positions = positions[matches]
        records = records[matches]
    return positions, records


def add_body(scores, query_tf):
    """Same raw TF, log10 IDF and cosine normalization as version 2."""
    query_norm_squared = 0.0
    for token, count in query_tf.items():
        df = body_index.df.get(token, 0)
        if not df:
            continue
        idf = tfidf_weight(1, df, NUM_DOCS)
        if idf == 0:
            continue
        query_weight = count * idf
        query_norm_squared += query_weight ** 2
        positions, records = posting_positions(body_index, BODY_INDEX_BASE_DIR, token)
        contribution = records["tf"].astype(np.float64) * (query_weight * idf)
        np.add.at(scores, positions, contribution)

    if query_norm_squared == 0:
        return

    # Work only on matching rows. Empty norms must not produce NaN or infinity.
    active = np.flatnonzero(scores)
    denominator = math.sqrt(query_norm_squared) * _norms[active]
    valid = denominator > 0
    scores[active[~valid]] = 0.0
    active = active[valid]
    if len(active):
        scores[active] /= denominator[valid]
        best = scores[active].max()
        if best > 0:
            scores[active] *= BODY_WEIGHT / best


def add_field(scores, terms, index, directory, weight):
    """Award each distinct matching term one vote in the given field."""
    if index is None or weight <= 0:
        return
    for token in terms:
        positions, _ = posting_positions(index, directory, token)
        np.add.at(scores, positions, weight / len(terms))


def best_candidates(scores, limit):
    """Pick the strongest matches. Positions already follow increasing IDs."""
    active = np.flatnonzero(scores > 0)
    if len(active) > limit:
        values = scores[active]
        boundary = len(values) - limit
        cutoff = np.partition(values, boundary)[boundary]
        above = active[values > cutoff]
        tied = active[values == cutoff]
        remaining = limit - len(above)
        active = np.concatenate((above, tied[:remaining]))

    order = np.lexsort((active, -scores[active]))
    candidates = []
    relevance = {}
    for position in active[order]:
        doc_id = int(_doc_ids[position])
        candidates.append((str(doc_id), id_to_title[doc_id]))
        relevance[doc_id] = float(scores[position])
    return candidates, relevance


def title_adjustment(title, query_words, query_pairs, normalized_query):
    """Experimental title evidence for /search only. No special query names."""
    normalized_title = " ".join(title.casefold().split())
    # Compare the full text here so that removing stopwords cannot create
    # an artificial exact match between different titles.
    if normalized_title == normalized_query:
        return 0.15

    bonus = 0.0
    if query_pairs:
        words = tokenize(title)
        title_pairs = set(zip(words, words[1:]))
        overlap = len(query_pairs.intersection(title_pairs))
        bonus = 0.08 * overlap / len(query_pairs)

    # A user explicitly seeking a disambiguation page should still find it.
    if normalized_title.endswith("(disambiguation)") and "disambiguation" not in query_words:
        bonus -= 0.08
    return bonus


def ranked_search(query, query_tf):
    """Search locally with a new score array on every request."""
    scores = np.zeros(len(_doc_ids), dtype=np.float64)
    if BODY_WEIGHT > 0:
        add_body(scores, query_tf)
    terms = query_tf.keys()
    add_field(scores, terms, title_index, TITLE_INDEX_BASE_DIR, TITLE_WEIGHT)
    add_field(scores, terms, anchor_index, ANCHOR_INDEX_BASE_DIR, ANCHOR_WEIGHT)

    candidates, relevance = best_candidates(scores, CANDIDATE_LIMIT)
    ranked = rerank_with_popularity(candidates, relevance, query)
    return ranked[:MAX_RESULTS]


def rerank_with_popularity(candidates, scores, query):
    """Reorder the top text matches using log-scaled PageRank and pageviews."""
    if not candidates or (not USE_TITLE_SIGNALS and PR_WEIGHT == 0 and PV_WEIGHT == 0):
        return candidates

    # Keep the text ranking when optional popularity data is unavailable.
    if pagerank_scores is None or wid2pv is None:
        return candidates

    rows = []
    for wiki_id, title in candidates:
        doc_id = int(wiki_id)
        relevance = scores[doc_id]
        pr = math.log1p(pagerank_scores.get(doc_id, 0))
        pv = math.log1p(wid2pv.get(doc_id, 0))
        rows.append((doc_id, title, relevance, pr, pv))

    # Normalize within the candidate set, exactly as in the experiment.
    max_relevance = max(row[2] for row in rows) or 1
    max_pr = max(row[3] for row in rows) or 1
    max_pv = max(row[4] for row in rows) or 1
    relevance_weight = 1 - PR_WEIGHT - PV_WEIGHT

    if USE_TITLE_SIGNALS:
        query_words = tokenize(query)
        query_pairs = set(zip(query_words, query_words[1:]))
        normalized_query = " ".join(query.casefold().split())

    ranked = []
    for doc_id, title, relevance, pr, pv in rows:
        score = (
            relevance_weight * relevance / max_relevance
            + PR_WEIGHT * pr / max_pr
            + PV_WEIGHT * pv / max_pv
        )
        if USE_TITLE_SIGNALS:
            score += title_adjustment(title, query_words, query_pairs, normalized_query)
        ranked.append((doc_id, title, score))

    # Use the document ID to break ties deterministically.
    ranked.sort(key=lambda row: (-row[2], row[0]))
    results = []
    for doc_id, title, score in ranked:
        results.append((str(doc_id), title))
    return results


class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False


@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    query_tf = Counter(tokenize(query))
    if not query_tf:
        return jsonify(res)

    if body_index is None or not body_doc_norms or not id_to_title or NUM_DOCS <= 0:
        return jsonify({"error": "Load the search data before serving queries."}), 503

    res = ranked_search(query, query_tf)
    # END SOLUTION
    return jsonify(res)


@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the
        staff-provided tokenizer from Assignment 3 (GCP part) to do the
        tokenization and remove stopwords.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    query_tf = Counter(tokenize(query))
    if not query_tf:
        return jsonify(res)

    if body_index is None or not body_doc_norms or not id_to_title or NUM_DOCS <= 0:
        return jsonify({"error": "Load the body index, norms and titles first."}), 503

    scores = body_cosine_scores(query_tf)
    res = top_results(scores)
    # END SOLUTION
    return jsonify(res)


@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the
        tokenization and remove stopwords. For example, a document
        with a title that matches two distinct query words will be ranked before a
        document with a title that matches only one distinct query word,
        regardless of the number of times the term appeared in the title (or
        query).

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    if title_index is None or not id_to_title:
        return jsonify({"error": "Load the title index and titles first."}), 503

    res = binary_rank(query, title_index, TITLE_INDEX_BASE_DIR)
    # END SOLUTION
    return jsonify(res)


@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD
        IN THE ANCHOR TEXT of articles, ordered in descending order of the
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page.
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment
        3 (GCP part) to do the tokenization and remove stopwords. For example,
        a document with a anchor text that matches two distinct query words will
        be ranked before a document with anchor text that matches only one
        distinct query word, regardless of the number of times the term appeared
        in the anchor text (or query).

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    if anchor_index is None or not id_to_title:
        return jsonify({"error": "Load the anchor index and titles first."}), 503

    res = binary_rank(query, anchor_index, ANCHOR_INDEX_BASE_DIR)
    # END SOLUTION
    return jsonify(res)


@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    if pagerank_scores is None:
        return jsonify({"error": "Load PageRank scores first."}), 503

    # Retrieve PageRank scores in the requested order
    for wiki_id in wiki_ids:

        doc_id = int(wiki_id)

        # Return zero if the article has no PageRank score
        score = pagerank_scores.get(doc_id, 0.0)

        res.append(float(score))

    # END SOLUTION
    return jsonify(res)


@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    if wid2pv is None:
        return jsonify({"error": "Load page views first."}), 503

    # Retrieve page view counts in the requested order
    for wiki_id in wiki_ids:

        doc_id = int(wiki_id)

        # Return zero if the article has no recorded page views
        views = wid2pv.get(doc_id, 0)

        res.append(int(views))

    # END SOLUTION
    return jsonify(res)


def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # Initialize local data here before deploying the standalone server.
    app.run(host='0.0.0.0', port=8080, debug=False)
