# DeepWalk on BlogCatalog, compared with baselines (Micro-F1 / Macro-F1)

This reproduces the BlogCatalog experiment in Perozzi, Al-Rfou & Skiena,
*DeepWalk: Online Learning of Social Representations* (KDD 2014), Section 6.1.1 and Table 2.
It also compares DeepWalk with the paper's baselines, using the same classifier and the same random splits,
including the settings where only 1–10% of the nodes are labelled.

| Method | What it is |
|---|---|
| **DeepWalk** | random walks + SkipGram with hierarchical softmax (γ = 80, t = 40, w = 10, d = 128) |
| **SpectralClustering** | the d = 500 smallest eigenvectors of the normalized graph Laplacian |
| **Modularity** | the d = 500 top eigenvectors of the modularity matrix |
| **Majority** | always predicts the most frequent labels in the training set |

d = 500 for the baselines is the setting the paper uses ("Tang and Liu's preferred dimensionality").
EdgeCluster and wvRN from the paper are not reimplemented here.

## Files

| File | What it is |
|---|---|
| `deepwalk_blogcatalog.py` | The whole pipeline: download, DeepWalk, baselines, scoring, figures |
| `requirements.txt` | Python packages to install |

## Setup in VS Code

1. **Install Python 3.10–3.13** from python.org. In VS Code, install the **Python** extension (by Microsoft).
2. **Make a project folder**, e.g. `deepwalk-blogcatalog`, and put the two files above in it.
   In VS Code: **File → Open Folder…** and choose that folder.
3. **Open a terminal:** **Terminal → New Terminal**.
4. **Create and activate a virtual environment.**

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   Windows (PowerShell):
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   You should now see `(.venv)` at the start of the prompt.
5. **Point VS Code at it:** press `Cmd+Shift+P` (macOS) or `Ctrl+Shift+P` (Windows),
   run **Python: Select Interpreter**, and pick the one inside `.venv`.
6. **Install the packages:**
   ```bash
   pip install -r requirements.txt
   ```

## Getting the dataset

Nothing to do. On the first run the script downloads `blogcatalog.mat` (about 1.2 MB) into a `data/` folder,
from the DeepWalk authors' repository:

https://github.com/phanein/deepwalk/raw/master/example_graphs/blogcatalog.mat

If the download fails, open that link in a browser, save the file as `data/blogcatalog.mat`
inside your project folder, and run the script again.

The file holds `network`, the 10,312 × 10,312 adjacency matrix (333,983 undirected edges), and `group`,
the 10,312 × 39 label matrix (blog topic categories). The dataset comes from Lei Tang and Huan Liu,
*Relational Learning via Latent Social Dimensions*, KDD 2009.

## Running it

1. **Quick check** (a few minutes; fewer walks and smaller baselines, so the numbers are not meaningful):
   ```bash
   python deepwalk_blogcatalog.py --quick
   ```
2. **Full experiment:**
   ```bash
   python deepwalk_blogcatalog.py
   ```
   This took about 35 minutes on a 2-core machine; it is faster with more cores.
   Most of the time goes into training DeepWalk (about 4 min) and scoring the two 500-dimensional baselines.
   Adding `--shuffles 3` cuts the scoring time to roughly a third (the paper uses 10).
3. **Redraw the figures** after changing their style, without rerunning anything:
   ```bash
   python deepwalk_blogcatalog.py --plot-only
   ```

Other options (`python deepwalk_blogcatalog.py --help` lists them all):

| Option | Meaning | Default |
|---|---|---|
| `--walks` | γ, walks per vertex | 80 |
| `--walk-length` | t, vertices per walk | 40 |
| `--window` | w, window size | 10 |
| `--dim` | d for DeepWalk | 128 |
| `--baseline-dim` | d for SpectralClustering and Modularity | 500 |
| `--ratios` | labelled shares used for training | 0.01 0.02 0.05 0.1 … 0.9 |
| `--shuffles` | random train/test splits per share | 10 |
| `--no-baselines` | run DeepWalk only | off |
| `--workers` | CPU threads | number of cores − 1 |

## Output (in `results/`)

* `f1_micro_slide.png`: slide-style figure with the "strong when labels are scarce" banner and headline numbers
* `f1_micro.png`, `f1_macro.png`: plain figures for the report, with ±1 standard deviation bands
* `f1_scores.csv`: every method and labelled share, with the paper's Table 2 numbers alongside where they exist
* `deepwalk_embeddings.npy`: the 10,312 × 128 DeepWalk embedding

## How it is scored (Section 6.1 of the paper)

For each labelled share, a random part of the nodes is used to train a one-vs-rest logistic regression
(LIBLINEAR solver) and the rest are used for testing. Each test node gets its k most probable labels,
where k is its true number of labels. This is repeated over 10 random splits, and the averages of Micro-F1
and Macro-F1 are reported. All methods use exactly the same splits.

## Results from my run (Micro-F1, %; paper's Table 2 in brackets)

| Labelled | DeepWalk | SpectralClustering | Modularity | Majority |
|---|---|---|---|---|
| 1% | 25.14 | 16.82 | 17.10 | 14.99 |
| 2% | 28.84 | 19.47 | 19.79 | 15.56 |
| 5% | 33.03 | 24.00 | 22.93 | 15.96 |
| 10% | 35.74 [36.00] | 28.82 [31.06] | 26.81 [27.35] | 16.12 [16.51] |
| 20% | 38.25 [38.20] | 34.47 [34.95] | 31.39 [30.74] | 16.41 [16.66] |
| 30% | 39.59 [39.60] | 37.45 [37.27] | 34.17 [31.77] | 16.80 [16.61] |
| 50% | 41.21 [41.00] | 40.55 [39.97] | 36.99 [34.09] | 16.87 [16.91] |
| 70% | 41.98 [41.50] | 42.33 [41.66] | 38.62 [36.08] | 16.67 [16.92] |
| 90% | 42.80 [42.00] | 43.60 [42.62] | 39.82 [38.18] | 16.86 [17.26] |

DeepWalk is clearly ahead when few labels are available, and SpectralClustering catches up from about 70%
labelled. That is the same pattern the paper reports. The full table, including Macro-F1, is in `f1_scores.csv`.
Your numbers will differ slightly, because the walks, SGD and splits are random.

## Implementation choices to mention in the report

* The eigenvector rows of the two spectral baselines are scaled to unit length before classification.
  Raw eigenvector entries are tiny (about 1/√n), and LIBLINEAR's default regularization then shrinks them
  to almost nothing (Micro-F1 around 17%). The paper doesn't say how it scaled these features.
* The baseline results depend on their dimension. With `--baseline-dim 128`, the same size as DeepWalk,
  SpectralClustering scored higher than DeepWalk on Micro-F1 from about 5% labelled upwards in my tests.
  DeepWalk kept its lead only at 1% labelled on Micro-F1, and up to about 10% labelled on Macro-F1.
  So "strong when labels are scarce" holds under the paper's protocol (baselines at d = 500),
  but the size of the gap depends on that choice.
* DeepWalk itself uses gensim's SkipGram with hierarchical softmax and one pass of SGD, not the authors'
  original code, so small differences from Table 2 are expected.

## Troubleshooting

* **`SSL: CERTIFICATE_VERIFY_FAILED` on macOS:** run `Install Certificates.command` from your Python
  folder in Applications, or download the data file manually as described above.
* **`pip install gensim` fails:** create the `.venv` with Python 3.12 instead.
* **It is slow:** check that gensim's fast routines are in use:
  `python -c "from gensim.models.word2vec import FAST_VERSION; print(FAST_VERSION)"` should print 0 or higher, not −1.
  You can also run with `--shuffles 3`.
