# GitHub tag, Zenodo archive, and DOI: exact steps

**Status (26 November 2026):** complete. The local repository is committed and tagged `v1.0.0`; it is pushed to <https://github.com/CHXY-JYOU/PeerJ_CS_repro> and the `v1.0.0` release is published. The Zenodo record <https://zenodo.org/records/24558603> is published, and the version DOI **`10.5281/zenodo.24558603`** resolves (HTTP 200) to that record. The DOI is in the manuscript, cover letter, README, and `CITATION.cff`. The archived ZIP predates the GitHub account switch from `wangyage` to `CHXY-JYOU`; its internal `CITATION.cff` still names the old URL, while the live GitHub repository and the submission package now use `CHXY-JYOU`. The DOI and record-level metadata are unaffected.

## 1. What must be true before you start

- [ ] GitHub account that will own `PeerJ_CS_repro`.
- [ ] Zenodo account (same email as GitHub is convenient).
- [x] Git for Windows is installed at `C:\Program Files\Git\cmd\git.exe`; it is not on `PATH`, so use the full path or add it to `PATH`. Version 2.43.0.

- [ ] The LexRAG license situation is understood. The upstream repository has no LICENSE file. Keep the raw corpus out of the repository and out of the Zenodo archive unless the LexRAG authors confirm redistribution. The current package already excludes raw data.

## 2. Create the GitHub repository

Create an **empty** repository named `PeerJ_CS_repro` on GitHub. Do not initialize it with a README, license, or `.gitignore`; the local folder already has those files.

The local repository is already initialized, committed, and tagged. From PowerShell, check it and add the remote:

```powershell
$git = "C:\Program Files\Git\cmd\git.exe"
cd /path/to/PeerJ_CS_repro

& $git status
& $git log --oneline -1
& $git tag -n1

# Remote owner is CHXY-JYOU; the repository must exist before this push.
& $git remote add origin https://github.com/CHXY-JYOU/PeerJ_CS_repro.git
& $git push -u origin main --tags
```

If the repository had to be recreated from scratch, the equivalent sequence is:

```powershell
& $git init -b main
& $git config user.name "Yage Wang"
& $git config user.email "your-email@example.com"
& $git add .
& $git commit -m "PeerJ CS submission v1.0.0: code, processed outputs, tables, and figures"
& $git tag -a v1.0.0 -m "PeerJ CS submission v1.0.0"
```

Do not initialize a second repository inside the existing one; the current commit already contains the 80 files listed in `git ls-files`.

Check that the repository contains no `.env`, API key, raw LexRAG corpus, or model weights:

```powershell
git ls-files | Select-String -Pattern "sk-|api_key|law_library.jsonl|dataset.json|\.npy"
```

`data/processed/*.jsonl`, `outputs/tables/*.csv`, and `outputs/figures/*.pdf` are intended to be public. The 70 MB `cache/law_vectors_dense.npy` must not be committed; `.gitignore` already excludes `cache/`.

## 3. Connect GitHub to Zenodo

1. Sign in to <https://zenodo.org>.
2. Go to **Settings → GitHub**.
3. Find `PeerJ_CS_repro` and switch the toggle **ON**.
4. Important: Zenodo only archives releases created **after** the toggle is on. Create the GitHub release after this step.

## 4. Create the release that Zenodo archives

On GitHub:

1. Open **Releases → Draft a new release**.
2. Choose tag `v1.0.0`.
3. Title: `PeerJ CS submission v1.0.0`.
4. Description: one paragraph summarizing code, processed outputs, tables, and figures.
5. Publish the release.

Zenodo will archive the release and mint a DOI. In the Zenodo record, copy the **Concept DOI** (the one that resolves to all versions), not only the version-specific DOI. The concept DOI is stable across later versions.

## 5. Put the DOI into the files

The version DOI `10.5281/zenodo.24558603` has been inserted into:

- `PeerJ_CS_repro/README.md`
- `PeerJ_CS_repro/CITATION.cff`
- `PeerJ_CS_submission/Manuscript_PeerJ_CS.docx` (Data and Code Availability)
- `PeerJ_CS_submission/Cover_Letter_PeerJ_CS.docx` and `.txt`
- `PeerJ_CS_submission/README_SUBMISSION.md`

The concept DOI for the record series is `10.5281/zenodo.24558602`; use it only if you need a citation that always resolves to the latest version. The version DOI is the correct one for the exact v1.0.0 artifact.

Commit and push after the GitHub remote exists:

```powershell
cd /path/to/PeerJ_CS_repro
git add README.md CITATION.cff docs/zenodo_metadata.json
git commit -m "Add Zenodo version DOI"
git push
```

## 6. If you cannot install Git

Use the GitHub web uploader:

1. Create the empty repository.
2. Drag the contents of `PeerJ_CS_repro` into the web uploader (not the folder itself).
3. Commit to `main`.
4. Create a release from a new tag `v1.0.0` in the GitHub UI.
5. Continue with the Zenodo toggle and release steps above.

Do not upload `cache/`, raw LexRAG data, model weights, or API keys.

## 7. Verify the archive

```powershell
# After the release, open the DOI in a browser; it must resolve to the Zenodo record.
# Check that the record has:
# - title and author list
# - version v1.0.0
# - license MIT (code) and a data-use note
# - files: README, code, prompts, processed outputs, tables, figures
```

Do not submit the manuscript while the DOI field still says `XXXXXXX`.
