"""
DeepWalk on BlogCatalog, compared with spectral baselines, scored with
Micro-F1 and Macro-F1.

Reproduces the BlogCatalog experiment from:
  B. Perozzi, R. Al-Rfou, S. Skiena. DeepWalk: Online Learning of Social
  Representations. KDD 2014 (Section 6.1.1, Table 2).

Methods (all scored with the same classifier on the same random splits)
  DeepWalk            random walks + SkipGram with hierarchical softmax, d = 128
  SpectralClustering  d = 500 smallest eigenvectors of the normalized Laplacian
  Modularity          d = 500 top eigenvectors of the modularity matrix
  Majority            predicts the most frequent training labels

Pipeline
  1. Download blogcatalog.mat (10,312 nodes, 333,983 edges, 39 labels).
  2. DeepWalk: gamma walks per node of length t (Algorithm 1), then SkipGram
     (Algorithm 2) with gensim's Word2Vec.
  3. Baselines: eigenvectors with scipy (the d = 500 used in the paper).
  4. Evaluate: one-vs-rest logistic regression (LIBLINEAR). Train on a share
     of the labelled nodes, predict the top-k labels for each test node
     (k = its true number of labels), repeat over random splits, report the
     average Micro-F1 and Macro-F1.
  5. Save a CSV and the figures.

Run
  python deepwalk_blogcatalog.py              # full run
  python deepwalk_blogcatalog.py --quick      # smoke test, a few minutes
  python deepwalk_blogcatalog.py --help       # all options
"""

import argparse
import csv
import os
import sys
import time
import urllib.request
import warnings

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from gensim.models import Word2Vec
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize

DATA_URL = (
    "https://github.com/phanein/deepwalk/raw/master/"
    "example_graphs/blogcatalog.mat"
)

# Labelled shares used for training. The paper's Table 2 covers 10%..90%;
# 1%, 2% and 5% are added to look at the regime where labels are scarce.
DEFAULT_RATIOS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Table 2 of the paper (BlogCatalog), in percent, for 10%..90% labelled.
PAPER_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
PAPER = {
    "DeepWalk": {
        "micro": [36.00, 38.20, 39.60, 40.30, 41.00, 41.30, 41.50, 41.50, 42.00],
        "macro": [21.30, 23.80, 25.30, 26.30, 27.30, 27.60, 27.90, 28.20, 28.90]},
    "SpectralClustering": {
        "micro": [31.06, 34.95, 37.27, 38.93, 39.97, 40.99, 41.66, 42.42, 42.62],
        "macro": [19.14, 23.57, 25.97, 27.46, 28.31, 29.46, 30.13, 31.38, 31.78]},
    "Modularity": {
        "micro": [27.35, 30.74, 31.77, 32.97, 34.09, 36.13, 36.08, 37.23, 38.18],
        "macro": [17.36, 20.00, 20.80, 21.85, 22.65, 23.41, 23.89, 24.20, 24.97]},
    "Majority": {
        "micro": [16.51, 16.66, 16.61, 16.70, 16.91, 16.99, 16.92, 16.49, 17.26],
        "macro": [2.52, 2.55, 2.52, 2.58, 2.58, 2.63, 2.61, 2.48, 2.62]},
}

# Colours close to the slide deck: teal, navy, orange, grey.
COLORS = {"DeepWalk": "#3A8C8A", "SpectralClustering": "#2E4A7D",
          "Modularity": "#D4883E", "Majority": "#9AA0A6"}


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def download_blogcatalog(data_dir):
    """Download blogcatalog.mat into data_dir if it is not there already."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "blogcatalog.mat")
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        print(f"[data] found {path}")
        return path
    print(f"[data] downloading BlogCatalog from\n       {DATA_URL}")
    try:
        urllib.request.urlretrieve(DATA_URL, path)
    except Exception as err:  # network or SSL problems
        sys.exit(
            f"\nDownload failed: {err}\n"
            "Download the file manually from the URL above and save it as "
            f"{path}, then run the script again.\n"
            "(On macOS, an SSL error usually means you need to run "
            "'Install Certificates.command' in your Python folder.)"
        )
    if os.path.getsize(path) < 1_000_000:
        sys.exit(f"Downloaded file looks wrong ({os.path.getsize(path)} bytes). "
                 "Delete it and download it manually.")
    print(f"[data] saved to {path}")
    return path


def load_blogcatalog(path):
    """Return the adjacency matrix A (CSR) and the label matrix Y (CSR)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # newer SciPy sparse-array notice
        mat = sio.loadmat(path)
    A = sp.csr_matrix(mat["network"], dtype=np.float64)
    Y = sp.csr_matrix(mat["group"], dtype=np.int8)
    A.setdiag(0)
    A.eliminate_zeros()
    n = A.shape[0]
    print(f"[data] |V| = {n:,}   |E| = {A.nnz // 2:,}   |Y| = {Y.shape[1]} labels")
    return A, Y


# --------------------------------------------------------------------------
# 2. DeepWalk: random walks (Algorithm 1) and SkipGram (Algorithm 2)
# --------------------------------------------------------------------------
def generate_walks(A, num_walks, walk_length, rng):
    """
    gamma = num_walks passes over the vertices. In each pass every vertex
    starts one walk, in a freshly shuffled order, and the walk moves to a
    uniformly random neighbour of the current vertex until it has
    walk_length vertices. All walks in a pass are advanced together with
    numpy. Returns an int32 array of shape (num_walks * n, walk_length).
    """
    n = A.shape[0]
    indptr, indices = A.indptr, A.indices
    degree = np.diff(indptr)
    walks = np.empty((num_walks * n, walk_length), dtype=np.int32)
    for p in range(num_walks):
        block = walks[p * n:(p + 1) * n]
        block[:, 0] = rng.permutation(n)          # Shuffle(V)
        for step in range(1, walk_length):
            cur = block[:, step - 1]
            deg = degree[cur]
            offset = (rng.random(n) * deg).astype(np.int64)
            pos = indptr[cur] + np.minimum(offset, np.maximum(deg - 1, 0))
            nxt = indices[np.minimum(pos, indices.size - 1)]
            block[:, step] = np.where(deg > 0, nxt, cur)  # stay put if isolated
    return walks


class WalkCorpus:
    """Feeds the walks to gensim as lists of string tokens, without
    building all 33 million strings in memory at once."""

    def __init__(self, walks, n):
        self.walks = walks
        self.tokens = np.array([str(i) for i in range(n)], dtype=object)

    def __iter__(self):
        for row in self.walks:
            yield self.tokens[row].tolist()


def deepwalk_embeddings(A, args):
    n = A.shape[0]
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    walks = generate_walks(A, args.walks, args.walk_length, rng)
    print(f"[deepwalk] {walks.shape[0]:,} walks, {walks.size:,} vertex visits "
          f"({time.time() - t0:.0f}s)")
    print("[deepwalk] training SkipGram (the slow part)...")
    t0 = time.time()
    model = Word2Vec(
        sentences=WalkCorpus(walks, n),
        vector_size=args.dim,    # d
        window=args.window,      # w
        sg=1,                    # SkipGram
        hs=1, negative=0,        # hierarchical softmax (Huffman tree), no negative sampling
        min_count=0,             # keep every vertex
        sample=0,                # no down-sampling of frequent vertices
        alpha=0.025, min_alpha=0.0001,  # learning rate decays linearly from 0.025
        epochs=args.epochs,
        workers=args.workers,
        seed=args.seed,
    )
    X = np.vstack([model.wv[str(i)] for i in range(n)])
    print(f"[deepwalk] done in {time.time() - t0:.0f}s, embeddings {X.shape}")
    return X


# --------------------------------------------------------------------------
# 3. Baselines from the paper (Section 5.2)
# --------------------------------------------------------------------------
def spectral_embeddings(A, d):
    """d smallest eigenvectors of the normalized Laplacian
    L = I - D^-1/2 A D^-1/2, i.e. the d largest of D^-1/2 A D^-1/2.
    Rows are scaled to unit length before classification."""
    t0 = time.time()
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = sp.diags(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    S = (d_inv_sqrt @ A @ d_inv_sqrt).tocsr()
    _, vecs = eigsh(S, k=d, which="LA")
    print(f"[spectral] {d} eigenvectors in {time.time() - t0:.0f}s")
    return normalize(vecs)


def modularity_embeddings(A, d):
    """d top eigenvectors of the modularity matrix B = A - k k^T / 2m,
    applied without forming the dense matrix. Rows scaled to unit length."""
    t0 = time.time()
    k = np.asarray(A.sum(axis=1)).ravel()
    two_m = k.sum()
    n = A.shape[0]
    B = LinearOperator((n, n), dtype=np.float64,
                       matvec=lambda x: A @ x - k * (k @ x) / two_m)
    _, vecs = eigsh(B, k=d, which="LA")
    print(f"[modularity] {d} eigenvectors in {time.time() - t0:.0f}s")
    return normalize(vecs)


# --------------------------------------------------------------------------
# 4. Multi-label classification, scored with Micro-F1 and Macro-F1
# --------------------------------------------------------------------------
def top_k_predictions(scores, k):
    """For each row, mark the k[i] labels with the highest score."""
    m, L = scores.shape
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    ranks[np.arange(m)[:, None], order] = np.arange(L)[None, :]
    return (ranks < k[:, None]).astype(np.int8)


def evaluate(X, Y, splits, ratios, n_jobs, name):
    """X = node features, or None for the Majority baseline.
    Y = dense 0/1 label matrix. splits = list of node permutations."""
    n = Y.shape[0]
    rows = []
    for ratio in ratios:
        micro, macro = [], []
        for perm in splits:
            n_train = int(ratio * n)
            tr, te = perm[:n_train], perm[n_train:]
            k = Y[te].sum(axis=1)                  # how many labels each test node has
            if X is None:                          # Majority: same ranking for every node
                freq = Y[tr].sum(axis=0).astype(float)
                scores = np.tile(freq, (len(te), 1))
            else:
                clf = OneVsRestClassifier(
                    LogisticRegression(solver="liblinear"), n_jobs=n_jobs)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # labels missing from small training sets
                    clf.fit(X[tr], Y[tr])
                    scores = clf.predict_proba(X[te])
            pred = top_k_predictions(scores, k)
            micro.append(f1_score(Y[te], pred, average="micro", zero_division=0))
            macro.append(f1_score(Y[te], pred, average="macro", zero_division=0))
        rows.append({"method": name, "ratio": ratio,
                     "micro": 100 * np.mean(micro), "micro_std": 100 * np.std(micro),
                     "macro": 100 * np.mean(macro), "macro_std": 100 * np.std(macro)})
        print(f"   {name:<18s} {ratio * 100:>4.0f}%   Micro-F1 {rows[-1]['micro']:6.2f}   "
              f"Macro-F1 {rows[-1]['macro']:6.2f}")
    return rows


# --------------------------------------------------------------------------
# 5. Output: CSV, console table, figures
# --------------------------------------------------------------------------
def paper_value(method, ratio, metric):
    if method in PAPER and ratio in PAPER_RATIOS:
        return PAPER[method][metric][PAPER_RATIOS.index(ratio)]
    return None


def save_csv(results, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "labelled_ratio", "micro_f1", "micro_f1_std",
                    "macro_f1", "macro_f1_std", "paper_micro_f1", "paper_macro_f1"])
        for r in results:
            pm, pM = paper_value(r["method"], r["ratio"], "micro"), paper_value(r["method"], r["ratio"], "macro")
            w.writerow([r["method"], f"{r['ratio']:.2f}", f"{r['micro']:.2f}", f"{r['micro_std']:.2f}",
                        f"{r['macro']:.2f}", f"{r['macro_std']:.2f}",
                        "" if pm is None else pm, "" if pM is None else pM])
    print(f"[out] scores saved to {path}")


def load_csv(path):
    """Read f1_scores.csv back, so the figures can be redrawn without rerunning."""
    results = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            results.append({"method": row["method"], "ratio": round(float(row["labelled_ratio"]), 4),
                            "micro": float(row["micro_f1"]), "micro_std": float(row["micro_f1_std"]),
                            "macro": float(row["macro_f1"]), "macro_std": float(row["macro_f1_std"])})
    return results


def by_method(results):
    out = {}
    for r in results:
        out.setdefault(r["method"], []).append(r)
    return out


def headline(results, metric, ratio):
    """DeepWalk vs the best other learned representation at a given ratio."""
    table = by_method(results)
    dw = next(r[metric] for r in table["DeepWalk"] if r["ratio"] == ratio)
    best_name, best = max(((m, next(r[metric] for r in rows if r["ratio"] == ratio))
                           for m, rows in table.items() if m not in ("DeepWalk", "Majority")),
                          key=lambda x: x[1])
    return dw, best, best_name


def catch_up_note(results, metric):
    """First ratio from which a baseline matches DeepWalk and stays level or ahead."""
    table = by_method(results)
    dw = {r["ratio"]: r[metric] for r in table["DeepWalk"]}
    for m, rows in table.items():
        if m in ("DeepWalk", "Majority"):
            continue
        ahead = [r["ratio"] for r in rows if r[metric] >= dw[r["ratio"]]]
        ratios = sorted(dw)
        for i, rr in enumerate(ratios):
            if all(x in ahead for x in ratios[i:]):
                return f"With ≥ {rr * 100:.0f}% labelled, {m} catches up on BlogCatalog"
    return "DeepWalk stays ahead at every labelled share on BlogCatalog"


def plot_lines(ax, results, metric, methods, error_bars):
    table = by_method(results)
    ratios = [r["ratio"] for r in table["DeepWalk"]]
    xs = np.arange(len(ratios))
    for m in methods:
        if m not in table:
            continue
        ys = [r[metric] for r in table[m]]
        sd = [r[metric + "_std"] for r in table[m]]
        ax.plot(xs, ys, marker="o", markersize=7, linewidth=2.4,
                color=COLORS[m], label=m, zorder=3)
        if error_bars:
            ax.fill_between(xs, np.array(ys) - sd, np.array(ys) + sd,
                            color=COLORS[m], alpha=0.12, linewidth=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r * 100:.0f}%" for r in ratios])
    ax.set_xlim(-0.5, len(ratios) - 0.5)
    ax.yaxis.grid(True, color="#D9D9D9", linewidth=1)
    ax.xaxis.grid(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#7F7F7F")
    ax.tick_params(axis="both", labelsize=12, colors="#404040", length=0)
    ax.set_xlabel("Share of labelled vertices used for training", fontsize=13, color="#404040")
    return xs, ratios


def scarce_band(ax, ratios):
    """Shade the labelled shares of 10% and below."""
    idx = [i for i, r in enumerate(ratios) if r <= 0.1]
    if idx:
        ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color="#3A8C8A", alpha=0.07, zorder=0)
        ax.text((idx[0] + idx[-1]) / 2, 0.98, "few labels", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=11, color="#3A8C8A", style="italic")


def make_figures(results, out_dir, n_nodes, baseline_dim):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        print("[out] matplotlib not installed, skipping the figures")
        return
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "Aptos", "Arial", "Helvetica", "DejaVu Sans"]
    main_methods = ["DeepWalk", "SpectralClustering", "Modularity"]

    # (a) Slide-style figure: banner, chart, two headline numbers, note.
    fig = plt.figure(figsize=(10, 7.6))
    banner = fig.add_axes([0.04, 0.905, 0.92, 0.075])
    banner.axis("off")
    banner.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=banner.transAxes,
                                    boxstyle="round,pad=0,rounding_size=0.013",
                                    mutation_aspect=16, facecolor="#3A8C8A",
                                    edgecolor="none", clip_on=False))
    banner.text(0.025, 0.5, "1   Strong when labels are scarce", transform=banner.transAxes,
                color="white", fontsize=22, fontweight="bold", va="center")
    ax = fig.add_axes([0.1, 0.43, 0.86, 0.39])
    xs, ratios = plot_lines(ax, results, "micro", main_methods, error_bars=False)
    scarce_band(ax, ratios)
    ax.set_ylabel("Micro-F1 (%)", fontsize=13, color="#404040")
    paper_note = ", as in the paper" if baseline_dim == 500 else ""
    ax.set_title(f"BlogCatalog, {n_nodes:,} vertices (our run; baselines at d = {baseline_dim}{paper_note})",
                 fontsize=14, color="#262626", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=3, frameon=False, fontsize=12)

    dw, best, best_name = headline(results, "micro", 0.1)
    fig.text(0.06, 0.205, f"{dw:.2f} vs {best:.2f}", fontsize=28, fontweight="bold", color="#3A8C8A")
    fig.text(0.06, 0.165, "Micro-F1 with 10% labelled,", fontsize=13.5, color="#1F2A44")
    fig.text(0.06, 0.135, f"against the best baseline ({best_name})", fontsize=13.5, color="#1F2A44")
    lo = min(ratios)
    if lo < 0.1:
        dw_lo, best_lo, best_lo_name = headline(results, "micro", lo)
        fig.text(0.53, 0.205, f"{dw_lo:.2f} vs {best_lo:.2f}", fontsize=28, fontweight="bold", color="#3A8C8A")
        fig.text(0.53, 0.165, f"Micro-F1 with only {lo * 100:.0f}% labelled,", fontsize=13.5, color="#1F2A44")
        fig.text(0.53, 0.135, f"against the best baseline ({best_lo_name})", fontsize=13.5, color="#1F2A44")
    fig.text(0.06, 0.075, catch_up_note(results, "micro"),
             fontsize=14, color="#595959", style="italic")
    fig.text(0.06, 0.025, "DeepWalk: practice and theory  ·  COMP 5112", fontsize=10, color="#595959")
    path = os.path.join(out_dir, "f1_micro_slide.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[out] {path}")

    # (b) Plain figures for the report: Micro-F1 and Macro-F1, with ±1 std bands.
    for metric, label in (("micro", "Micro-F1 (%)"), ("macro", "Macro-F1 (%)")):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        xs, ratios = plot_lines(ax, results, metric, main_methods + ["Majority"], error_bars=True)
        scarce_band(ax, ratios)
        ax.set_ylabel(label, fontsize=13, color="#404040")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=11)
        fig.tight_layout()
        path = os.path.join(out_dir, f"f1_{metric}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[out] {path}")


def print_table(results):
    table = by_method(results)
    ratios = [r["ratio"] for r in table["DeepWalk"]]
    for metric in ("micro", "macro"):
        print(f"\n{metric.capitalize()}-F1 (%)   ours [paper]")
        print("Labelled  " + "".join(f"{m:>22s}" for m in table))
        for i, ratio in enumerate(ratios):
            cells = []
            for m in table:
                v = table[m][i][metric]
                p = paper_value(m, ratio, metric)
                cells.append(f"{v:6.2f}" + (f" [{p:5.2f}]" if p is not None else "        "))
            print(f"  {ratio * 100:>4.0f}%  " + "".join(f"{c:>22s}" for c in cells))


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="DeepWalk on BlogCatalog (Perozzi et al., 2014)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--walks", type=int, default=80, help="gamma: walks per vertex")
    p.add_argument("--walk-length", type=int, default=40, help="t: vertices per walk")
    p.add_argument("--window", type=int, default=10, help="w: window size")
    p.add_argument("--dim", type=int, default=128, help="d: DeepWalk embedding dimension")
    p.add_argument("--epochs", type=int, default=1,
                   help="passes of SGD over the walks (the paper makes one pass)")
    p.add_argument("--baseline-dim", type=int, default=500,
                   help="dimension of the spectral baselines (the paper uses 500)")
    p.add_argument("--no-baselines", action="store_true", help="run DeepWalk only")
    p.add_argument("--ratios", type=float, nargs="+", default=DEFAULT_RATIOS,
                   help="labelled shares used for training")
    p.add_argument("--shuffles", type=int, default=10,
                   help="random train/test splits per ratio (the paper uses 10)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot-only", action="store_true",
                   help="redraw the figures from results/f1_scores.csv without rerunning")
    p.add_argument("--quick", action="store_true",
                   help="smoke test: 10 walks per vertex, 100-dim baselines, 2 shuffles")
    args = p.parse_args()

    if args.plot_only:
        results = load_csv(os.path.join(args.out_dir, "f1_scores.csv"))
        make_figures(results, args.out_dir, 10312, args.baseline_dim)
        return

    if args.quick:
        args.walks, args.shuffles, args.baseline_dim = 10, 2, 100
        args.ratios = [0.01, 0.1, 0.5, 0.9]
    ratios = sorted(args.ratios)

    print(f"Settings: gamma={args.walks}, t={args.walk_length}, w={args.window}, "
          f"d={args.dim}, baselines d={args.baseline_dim}, shuffles={args.shuffles}, "
          f"workers={args.workers}\n")
    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    A, Y = load_blogcatalog(download_blogcatalog(args.data_dir))
    n = A.shape[0]

    features = {"DeepWalk": deepwalk_embeddings(A, args)}
    np.save(os.path.join(args.out_dir, "deepwalk_embeddings.npy"), features["DeepWalk"])
    if not args.no_baselines:
        features["SpectralClustering"] = spectral_embeddings(A, args.baseline_dim)
        features["Modularity"] = modularity_embeddings(A, args.baseline_dim)
        features["Majority"] = None

    # Every method is scored on exactly the same random splits.
    rng = np.random.default_rng(args.seed)
    splits = [rng.permutation(n) for _ in range(args.shuffles)]
    Yd = Y.toarray()

    print("\n[eval] one-vs-rest logistic regression, top-k label prediction")
    results = []
    for name, X in features.items():
        t0 = time.time()
        results += evaluate(X, Yd, splits, ratios, args.workers, name)
        print(f"   ({name} scored in {time.time() - t0:.0f}s)")

    print_table(results)
    print()
    save_csv(results, os.path.join(args.out_dir, "f1_scores.csv"))
    if not args.no_baselines and 0.1 in ratios:
        make_figures(results, args.out_dir, n, args.baseline_dim)
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
