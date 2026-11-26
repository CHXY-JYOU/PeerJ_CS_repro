# Data licensing and third-party materials

## This repository's code

The source code in this repository is released under the MIT License (`LICENSE`).

## LexRAG raw data

The LexRAG corpus (`dataset.json`, `law_library.jsonl`) is **not** licensed by this repository and is **not** redistributed here. At the time of preparation, the upstream repository

<https://github.com/CSHaitao/LexRAG>

did not contain a `LICENSE` file and did not state a license in its README. Do not assume that public availability equals permission to redistribute.

Before archiving raw data on Zenodo or attaching it to a PeerJ submission:

1. Ask the LexRAG authors for the license and the permitted redistribution form; or
2. Keep the raw data out of the archive, provide the upstream URL, and state that users must obtain it under the original terms.

## Processed outputs

`data/processed/` contains derived model outputs (rewrites, generations, per-query retrieval cache). They are provided to make the reported results reproducible. They do not transfer ownership of the LexRAG corpus, and their redistribution may still be subject to the upstream terms. If the authors do not obtain permission, keep these files in the private review copy and provide a script that regenerates them.

## Third-party models and APIs

- `BAAI/bge-large-zh-v1.5`: see the model card for its license.
- `qwen-turbo` / `qwen-plus`: governed by Alibaba Cloud DashScope terms.
- `bert-base-chinese`: see the HuggingFace model card.
- Python packages: see their respective licenses.

## No legal advice

This file records the licensing situation; it is not legal advice. The corresponding author is responsible for confirming redistribution rights before submission.
