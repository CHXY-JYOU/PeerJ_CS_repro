# Raw data (not committed)

The LexRAG corpus is **not** included in this repository. Run:

```bash
python scripts/download_lexrag.py
```

It downloads `dataset.json` and `law_library.jsonl` into:

```text
data/raw/LexRAG/data/
```

Why not bundled:

- The upstream repository `https://github.com/CSHaitao/LexRAG` has no `LICENSE` file and its README does not state a license.
- The files are third-party content; the MIT license of this repository does not cover them.
- Before publishing a Zenodo archive, confirm redistribution terms with the LexRAG authors or keep the raw files out of the archive and point to the original repository.

Expected counts:

| Item | Value |
|---|---|
| Dialogues | 1,013 |
| Queries (5 turns × dialogues) | 5,065 |
| Law articles (`law_library.jsonl` lines) | 17,229 |

The manuscript uses **17,229** everywhere. The upstream README says 17,228, but the released file has 17,229 unique records (IDs 0–17228); see `docs/LAW_COUNT_DECISION.md`.
