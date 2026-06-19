# Forging Better Axes — Replication Package

Replication code and data for:

> Boutyline, Andrei, and Elle Johnston. 2026. "Forging Better
> Axes: Evaluating and Improving the Reliability of Semantic Dimensions in Word
> Embeddings." *Sociological Methods and Research*.

The results in the article are produced by running two Jupyter notebooks:

- [`analyses/forging-axes-observed.ipynb`](analyses/forging-axes-observed.ipynb) — analyses of empirically observed semantic axes.
- [`analyses/forging-axes-sims.ipynb`](analyses/forging-axes-sims.ipynb) — the simulation studies.

Everything those notebooks need is in this repository **except the word
embeddings**, which are large and are distributed separately on OSF (see step 2).

## 1. Set up the Python environment

The code was run with **Python 3.10**. Use either conda or pip.

With conda (recommended — pins the interpreter and resolves everything):

```bash
conda env create -f environment.yml
conda activate forging-axes-replication
```

Or with pip, into a Python 3.10 environment:

```bash
pip install -r requirements.txt
```

## 2. Download the embeddings

The embeddings are **not** stored in this repository. Download them from our OSF 
repository by running (from the repository root):

```bash
python download_embeddings.py
```

This fetches the embedding models from OSF into the `embeddings/`
folder, recreating the folder tree the notebooks expect:

| Local folder | Contents | Source (OSF) |
|---|---|---|
| `embeddings/hathi59/` | our trained embedding (`hathi59.db`) | project `gvdct` — "Our own embeddings" |
| `embeddings/gnews/` | Google News word2vec (normalized) | project `p8wv3` — "Preprocessed third-party embeddings" |
| `embeddings/glove/` | GloVe 6B 300d (normalized) | project `p8wv3` |
| `embeddings/fasttext/` | fastText English Wikipedia (normalized) | project `p8wv3` |

The download is roughly **13 GB** in total, so it can take a while. The script
verifies each file's checksum and **skips files already present**, so it is safe
to re-run and it resumes if interrupted. No OSF account or token is required.

The third-party embeddings are derived works (re-normalized and re-serialized
from their originals); each `embeddings/<name>/README.md` documents the original
source, license, and how the file was produced.

## 3. Run the analyses

Launch Jupyter **from the repository root** so the notebooks' relative paths
(e.g. `embeddings/...`, `keywords/...`) resolve correctly:

```bash
jupyter notebook
```

Then open each notebook under `analyses/` to find the analyses used in the paper.

- `analyses/forging-axes-observed.ipynb`
- `analyses/forging-axes-sims.ipynb`

Notes:

- **Working directory.** The notebooks read data by relative path and therefore
  expect the repository root as the working directory. Launching `jupyter` from
  the root (as above) handles this. In VS Code, the included
  `.vscode/settings.json` already sets the notebook working directory to the
  repository root.
- **Quick test vs. full run.** The simulation notebook has a `TEST_RUN_ONLY`
  flag near the top. Leave it `True` for a fast sanity-check run, or set it to
  `False` to reproduce the full set of simulations from the paper (much slower).
- If a notebook reports it cannot find an embedding file, it means step 2 has
  not completed — run `python download_embeddings.py` and re-run the cell.

## License

Different parts of this repository are licensed or attributed differently:

- **Code** (the analysis notebooks and `.py` modules) is licensed under the
  **GNU General Public License v3.0** — see [`LICENSE`](LICENSE).
- The **survey-derived semantic evaluation data** in
  [`data/semdiff20_complete_preproc.csv`](data/semdiff20_complete_preproc.csv) is
  licensed under **Creative Commons Attribution-ShareAlike 4.0 International
  (CC BY-SA 4.0)** — see
  [`data/LICENSE-CC-BY-SA-4.0.txt`](data/LICENSE-CC-BY-SA-4.0.txt).
- [`data/axis_valdf_EPA_preproc.csv`](data/axis_valdf_EPA_preproc.csv) is
  **third-party Affect Control Theory data** (Smith-Lovin et al. 2019),
  redistributed with minor changes and with no explicit source license — see
  [`data/README.md`](data/README.md) for full attribution and provenance.

The word embeddings fetched by `download_embeddings.py` are distributed
separately and carry their own licenses, documented in each
`embeddings/<name>/README.md`.
