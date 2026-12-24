# English Wikipedia Search Engine

Final project for the Information Retrieval course (2026–2027).

This project implements a Flask search API for the course's English Wikipedia corpus of 6,348,910 articles. It combines text relevance with PageRank and pageview information, and uses local inverted indexes for efficient retrieval.

## Repository structure

| File | Purpose |
| --- | --- |
| `search_frontend.py` | Final V3 search engine, tokenizer, ranking methods and six Flask API endpoints. |
| `project_pipeline.py` | Offline index preparation, document norms, PageRank/pageviews loading, publishing, restoring and evaluation. Provides the `restore` and `serve` CLI commands. |
| `inverted_index_gcp.py` | Course-provided inverted index and binary posting-list readers/writers, kept unchanged. |
| `run_frontend_in_colab.ipynb` | Course notebook used for development and HTTP evaluation. |
| `queries_train.json` | The 30 labeled training queries provided by the course. |
| `run_frontend_in_gcp.sh` | Course deployment instructions adapted to our project, VM and data-loading process. Run the relevant sections manually. |
| `startup_script_gcp.sh` | VM environment setup with the course's package versions and NLTK stopwords. |

## Data and indexes

The project uses the [Google Cloud Storage bucket](https://console.cloud.google.com/storage/browser/information-retrieval-516411-bucket) `gs://information-retrieval-516411-bucket`. The processed artifacts are stored separately from the raw Wikipedia Parquet files.

| Bucket path | Contents |
| --- | --- |
| `postings_gcp/` | Body inverted index reused from Assignment 3. |
| `pr/` | PageRank output from Assignment 3. |
| `ir_project/v1/fields/title/` | Title inverted index (1,774,249 terms). |
| `ir_project/v1/fields/anchor/` | Incoming anchor-text inverted index (2,458,194 terms). |
| `ir_project/v1/fields/titles.pkl` | Wikipedia article ID-to-title mapping. |
| `ir_project/v1/norms.pkl` | Precomputed document TF-IDF vector norms. |
| `ir_project/v1/pagerank.pkl` | PageRank scores by article ID. |
| `ir_project/v1/pageviews.pkl` | English Wikipedia user pageview counts from August 2021. |
| `ir_project/v1/manifest.json` | Inventory and sizes of published derived files. |

The serving machine restores these artifacts to its local disk (approximately 7.5 GiB in our run). The index and mapping files are loaded as needed at startup or read locally during a query. Query results are computed on each request. No query-time external API or result cache is used.

### Offline preparation

The following functions in `project_pipeline.py` implement the preparation stages:

1. `build_fields(bucket, paths, root)` scans the source Parquet files once to build the title index, incoming anchor index and ID-to-title mapping. Term hashing partitions the postings for external sorting and binary writing.
2. `download_body(bucket, root)` retrieves the existing Assignment 3 body index.
3. `build_body_norms(root)` computes document vector norms from the available valid body postings.
4. `load_pagerank(bucket, root)` reads the previously computed PageRank.
5. `build_pageviews(root)` aggregates the August 2021 English Wikipedia user pageview data using the approach from Assignment 1.
6. `publish_data(bucket, root)` publishes derived artifacts. The manifest is written after the files have been uploaded.

The existing body index contains 495,515 terms. We identified 262 terms with incomplete posting locations and excluded them from the body index used for norms and retrieval, leaving 495,253 valid terms. Title and anchor indexes remain available for those terms when present.

These steps are needed to reproduce the prepared data. For ordinary deployment, use the published version and the restore command below. Avoid rebuilding or republishing the existing version unnecessarily.

## Ranking methods

The tokenizer lowercases text, extracts terms using the course regular expression, and removes English and course-specific stopwords. The required body, title and anchor methods use no stemming.

### Individual methods

- Body uses cosine similarity with raw term frequency and `idf(t) = log10(N / df(t))`. Document norms are precomputed offline.
- Title ranks by the number of distinct query terms present in the title.
- Anchor ranks by the number of distinct query terms in incoming anchor text linked to the target article.
- PageRank and pageviews return values by article ID. Unknown IDs return zero.

### Combined search (V3)

The final ranking uses two stages.

1. Compute a weighted text relevance score: 0.40 normalized body cosine similarity + 0.25 title coverage + 0.35 anchor coverage. Each coverage component is the fraction of distinct query terms matched.
2. Select the top 100 text candidates. Rerank them using 0.80 normalized text relevance + 0.10 normalized log-scaled PageRank + 0.10 normalized log-scaled pageviews. Popularity values use `log1p` and are normalized by their respective maxima within the candidate set.

The final API returns up to 100 results with deterministic document-ID tie-breaking. V3 uses NumPy arrays, direct decoding of the six-byte posting records, vectorized score accumulation and partial selection of the best candidates. The individual course endpoints retain their specified ranking behavior.

## Run the engine

### Google Colab

Open `run_frontend_in_colab.ipynb`, clone the repository and authenticate with Google Cloud if needed. Run the course setup cells, including NLTK stopword setup. The course's Colab storage library version requires the `legacy-cgi` compatibility package if the runtime uses Python 3.13.

For a fresh Colab runtime, restore and configure the frontend after cloning the repository and running the setup cells. Run from the cloned repository directory:

```python
from pathlib import Path
from google.cloud import storage
import project_pipeline as pipeline

data_dir = Path("/content/ir_project_data")
client = storage.Client(project="information-retrieval-516411")
bucket = client.bucket("information-retrieval-516411-bucket")

pipeline.restore_data(bucket, data_dir)
pipeline.configure(data_dir)
```

Start the course's background Flask process on port 5000 after configuration. If the frontend module is reloaded, configure it again before starting a new server. Use the original evaluation cells with the local or deployed base URL.

### First deployment on GCP

We deployed on Compute Engine in `us-central1-c` with an `e2-highmem-2` VM (2 vCPUs, 16 GiB RAM), Debian 12 and a 30 GB balanced persistent disk. The VM has a reserved external IPv4 address and an ingress firewall rule for TCP port 8080.

Use `run_frontend_in_gcp.sh` as a step-by-step deployment guide from the repository root. It is a set of commands for Cloud Shell and the VM, with a manual SSH transition. Do not execute all sections as a single script. Its cleanup commands are commented out.

After transferring the three Python files and installing dependencies via the startup script, run these commands on the VM as its application user:

```bash
~/venv/bin/python ~/project_pipeline.py restore \
  --root ~/ir_project_data \
  --bucket information-retrieval-516411-bucket \
  --project information-retrieval-516411
```

```bash
nohup ~/venv/bin/python ~/project_pipeline.py serve \
  --root ~/ir_project_data --port 8080 > ~/frontend.log 2>&1 &
tail -f ~/frontend.log
```

The data must be restored before Flask begins serving requests. A successful startup reports 6,348,910 loaded documents.

### Existing deployment

The project VM is named `instance-1`. A systemd service named `ir-search.service` was configured and enabled to start the following command automatically at boot, under the VM application user's account:

```bash
/home/tot10012000/venv/bin/python -u /home/tot10012000/project_pipeline.py serve --root /home/tot10012000/ir_project_data --port 8080
```

To recreate this service on the same VM image and user account, place the following unit in `/etc/systemd/system/ir-search.service`:

```ini
[Unit]
Description=Wikipedia Search Engine
After=network.target

[Service]
Type=simple
User=tot10012000
WorkingDirectory=/home/tot10012000
ExecStart=/home/tot10012000/venv/bin/python -u /home/tot10012000/project_pipeline.py serve --root /home/tot10012000/ir_project_data --port 8080
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

After restoring the data, run `sudo systemctl daemon-reload` and `sudo systemctl enable ir-search.service`. Start it with `sudo systemctl start ir-search.service` if it is the only frontend currently configured to listen on port 8080. When using this service, do not also launch a separate Flask process on the same port.

From Cloud Shell, start the existing VM and then check the service:

```bash
gcloud compute instances start instance-1 --zone=us-central1-c --project=information-retrieval-516411
gcloud compute ssh tot10012000@instance-1 --zone=us-central1-c --project=information-retrieval-516411
```

```bash
sudo systemctl status ir-search.service
sudo journalctl -u ir-search.service -n 30 --no-pager
```

The endpoint is `http://136.119.28.138:8080`. The VM is stopped between testing sessions to limit costs, so this URL is only reachable while the VM and service are running. To stop the VM after testing, exit SSH and run:

```bash
gcloud compute instances stop instance-1 --zone=us-central1-c --project=information-retrieval-516411
```

## API reference

| Method | Endpoint | Inputs | Output |
| --- | --- | --- | --- |
| GET | `/search` | `query` | Up to 100 ranked results. |
| GET | `/search_body` | `query` | Up to 100 body TF-IDF cosine results. |
| GET | `/search_title` | `query` | All matching titles ranked by binary coverage. |
| GET | `/search_anchor` | `query` | All matching anchor results ranked by binary coverage. |
| POST | `/get_pagerank` | JSON array of article IDs | PageRank scores in input order. |
| POST | `/get_pageview` | JSON array of article IDs | Pageview counts in input order. |

Text search returns JSON arrays of pairs, with an article ID represented as a string and its article title.

Examples (use the public IP when the VM is running):

```bash
curl "http://136.119.28.138:8080/search?query=machine+learning"

curl -X POST -H 'Content-Type: application/json' \
  -d '[233488, 53587467, 0]' \
  "http://136.119.28.138:8080/get_pagerank"
```

## Evaluation

We compared body-only retrieval, multiple body/title/anchor weight combinations, PageRank/pageview reranking and alternative candidate-selection strategies. We used a development split of 20 and a validation split of 10 of the course's 30 training queries. The validation queries were used during development, so these are development-set results.

The final V3 implementation preserved V2's full rankings on all 30 training queries while reducing average local retrieval time in a paired Flask test-client experiment from 0.915 s to 0.254 s.

Final evaluation using the course's HTTP evaluation code on the same 30 labeled training queries:

| Environment | Mean quality | Mean time | Max time | Successful queries |
| --- | ---: | ---: | ---: | ---: |
| Colab (local HTTP) | 0.3422 | 0.257 s | 0.470 s | 30/30 |
| GCP (public HTTP) | 0.3422 | 0.344 s | 0.599 s | 30/30 |

Quality is the course's harmonic mean of Precision@5 and F1@30. All six API methods were also tested against the public GCP server. No training query exceeded the 35-second limit in the final HTTP tests.

We additionally tested 100 distinct diagnostic queries (60 development and 40 held out until the ranking was frozen). These included open-ended and known-item queries, with no request failures. Known-item retrieval from indirect descriptions remains a limitation of our lexical ranking approach. These additional tests are separate from the course's hidden test set, and the quality values above do not predict an official grade.
