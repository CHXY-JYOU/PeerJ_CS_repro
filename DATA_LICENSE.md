# Data licensing and third-party materials

## This repository's code

The source code in this repository is released under the MIT License (`LICENSE`).

## LexRAG raw data

The LexRAG corpus (`dataset.json`, `law_library.jsonl`) is **not** licensed by this repository and is **not** redistributed here. At the time of preparation, the upstream repository

<https://github.com/CSHaitao/LexRAG>

did not contain a `LICENSE` file and did not state a license in its README. Do not assume that public availability equals permission to redistribute.

This repository, the Zenodo archive, and the PeerJ submission package therefore contain no raw LexRAG files. `scripts/download_lexrag.py` retrieves them from the upstream repository, and readers obtain the corpus under the original terms.

## Processed outputs

`data/processed/` contains derived model outputs (rewrites, generations, per-query retrieval cache). They are released under CC BY 4.0 to make the reported results reproducible; that license covers the derived files only and does not transfer ownership of the LexRAG corpus.

## Third-party models and APIs

- `BAAI/bge-large-zh-v1.5`: see the model card for its license.
- `qwen-turbo` / `qwen-plus`: governed by Alibaba Cloud DashScope terms.
- `bert-base-chinese`: see the HuggingFace model card.
- Python packages: see their respective licenses.

## No legal advice

This file records the licensing situation; it is not legal advice. The corresponding author is responsible for confirming redistribution rights before submission.
