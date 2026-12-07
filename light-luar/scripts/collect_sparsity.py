"""Summarizes the sparsity experiments on LIGHT's per-layer projections.

For each run: test R@8 / MRR on every dataset, the number of active (nonzero) input columns
of each layer's projection, and its effective support: the fewest hidden dimensions (columns)
holding 90% of the projection's energy (sum of squared column norms). Exact zeros rarely survive
Adam (a zeroed column gets an update of ~lr per entry at the next step), so the effective
support is the better measure of how few dimensions a layer really uses. For sparse runs it also
prints how much the supports of different layers overlap (Jaccard), compared with what
independent random subsets of the same sizes would give.

Usage (from light-luar/):
    python scripts/collect_sparsity.py [experiment_id ...]
"""
import argparse
import glob
import json
import os

import torch

# Repo root (this file is light-luar/scripts/<name>.py); LIGHT_DATA overrides the data location.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIGHT_DATA = os.environ.get("LIGHT_DATA", f"{REPO}/LIGHT-data")
OUTPUT = f"{LIGHT_DATA}/output"
DEFAULT_RUNS = ["amazon_luar", "amazon_light", "amazon_light_plr1e-3",
                "amazon_light_prox0.01", "amazon_light_prox0.1", "amazon_light_prox1.0",
                "amazon_light_std_plr1e-3",
                "amazon_light_stdprox0.3", "amazon_light_stdprox0.5", "amazon_light_stdprox0.8",
                "reddit_luar", "reddit_light", "reddit_light_stdprox0.3",
                "fanfic_luar", "fanfic_light", "fanfic_light_stdprox0.3"]
DATASETS = [("raw_amazon", "Amazon"), ("raw_all", "Reddit"), ("pan_paragraph", "Fanfic")]
NUM_LAYERS = 7


def test_scores(run):
    cells = []
    for dataset, _ in DATASETS:
        path = os.path.join(OUTPUT, run, "results", f"test_{dataset}.json")
        if os.path.exists(path):
            scores = json.load(open(path))
            cells.append(f"{100 * scores['test_R@8']:6.2f}/{100 * scores['test_MRR']:6.2f}")
        else:
            cells.append(f"{'-':^13}")
    return cells


def column_norms(run):
    """Per-layer input-column norms of the projections, or None for runs without them."""
    checkpoints = sorted(glob.glob(os.path.join(OUTPUT, run, "lightning_logs", "version_*", "checkpoints", "*.ckpt")))
    if not checkpoints:
        return None
    state_dict = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)["state_dict"]
    if "layer_linear.0.weight" not in state_dict:
        return None
    return [state_dict[f"layer_linear.{i}.weight"].float().norm(dim=0) for i in range(NUM_LAYERS)]


def effective_support(g, energy=0.9):
    """Mask of the fewest columns holding `energy` of the sum of squared column norms."""
    order = torch.argsort(g ** 2, descending=True)
    cumulative = torch.cumsum(g[order] ** 2, 0)
    k = int((cumulative < energy * cumulative[-1]).sum()) + 1
    mask = torch.zeros_like(g, dtype=torch.bool)
    mask[order[:k]] = True
    return mask


def jaccard(a, b):
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union else 0.0


def chance_jaccard(n_a, n_b, n):
    """Expected Jaccard of two independent uniformly random subsets of sizes n_a and n_b out of n."""
    intersection = n_a * n_b / n
    return intersection / (n_a + n_b - intersection)


def main(runs):
    print("== Test R@8 / MRR")
    print(f"{'run':26s}" + "".join(f"{name:>15s}" for _, name in DATASETS))
    for run in runs:
        print(f"{run:26s}" + "".join(f"{cell:>15s}" for cell in test_scores(run)))

    print("\n== Input columns per layer, out of 768 (L0 = embeddings ... L6 = last layer): "
          "nonzero | effective support (90% energy)")
    supports = {}
    for run in runs:
        norms = column_norms(run)
        if norms is None:
            continue
        supports[run] = [effective_support(g) for g in norms]
        print(f"{run:26s} " + "  ".join(f"{int((g > 0).sum()):3d}|{int(m.sum()):3d}" for g, m in zip(norms, supports[run])))

    for run, masks in supports.items():
        n = masks[0].numel()
        if min(m.sum().item() for m in masks) > n / 2:
            continue  # dense: supports overlap almost by construction
        print(f"\n== {run}: Jaccard overlap of effective supports between layers (chance level in brackets)")
        print("      " + "".join(f"{'L%d' % j:>13s}" for j in range(NUM_LAYERS)))
        for i in range(NUM_LAYERS):
            cells = []
            for j in range(NUM_LAYERS):
                chance = chance_jaccard(masks[i].sum().item(), masks[j].sum().item(), n)
                cells.append(f"{jaccard(masks[i], masks[j]):.2f} [{chance:.2f}]")
            print(f"  L{i}  " + "".join(f"{c:>13s}" for c in cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS)
    main(parser.parse_args().runs)
