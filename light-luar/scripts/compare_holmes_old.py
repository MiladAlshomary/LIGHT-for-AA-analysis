"""Breaks down the difference between our Holmes probing results and the paper's Figure 3.

The paper's numbers come from the May-2025 result files in
LIGHT-data/holmes/old_experiment/interpretability-experiment (LUAR: luar-reddit-layer-final.csv,
LIGHT-LUAR layers: mluar-redit-results/mluar-reddit-layer-<k>.csv), scored with
collect_holmes.paper_metric. This script reports:
  1. which leaderboard datasets each run has results for (missing ones are scored as 0);
  2. the paper metric on the datasets that every old and new run covers, so the
     remaining old-vs-new difference comes from the models alone;
  3. per-dataset raw-score agreement between the old and new models.

Usage (from light-luar/):
    python scripts/compare_holmes_old.py [--luar reddit_luar] [--light reddit_light]
"""
import argparse

import numpy as np
import pandas as pd

from collect_holmes import FLASH_PORTION, HOLMES, TYPES, load_scores, paper_metric

OLD = f"{HOLMES}/old_experiment/interpretability-experiment"
OLD_FILES = {"LUAR": f"{OLD}/luar-reddit-layer-final.csv"} | {
    f"L{k}": f"{OLD}/mluar-redit-results/mluar-reddit-layer-{k}.csv" for k in range(7)
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--luar", default="reddit_luar")
    parser.add_argument("--light", default="reddit_light")
    args = parser.parse_args()

    board = pd.read_csv(f"{HOLMES}/data/flash-holmes.csv", index_col=0)
    board = board[(board["train portion"] - FLASH_PORTION).abs() < 1e-9].set_index("probing dataset")
    types = board["linguistic subfield"]

    old = pd.DataFrame({k: pd.read_csv(f).groupby("probing_dataset")["score"].mean() for k, f in OLD_FILES.items()})
    new = load_scores(args.luar, args.light)

    def coverage(scores):
        present = scores.reindex(board.index).notna()
        return present.groupby(types).sum().reindex(TYPES).assign(leaderboard=types.value_counts())

    print("\n=== 1. leaderboard datasets with results, old (paper) runs ===")
    print(coverage(old).to_string())
    print("\n=== 1. leaderboard datasets with results, our runs ===")
    print(coverage(new).to_string())

    common = board.index[old.reindex(board.index).notna().all(axis=1) & new.reindex(board.index).notna().all(axis=1)]
    print(f"\n{len(common)} datasets covered by every run:", types[common].value_counts().to_dict())
    old_common = paper_metric(old.loc[common], board.loc[common]).reindex(TYPES)
    new_common = paper_metric(new.loc[common], board.loc[common]).reindex(TYPES)
    print("\n=== 2. paper metric on common datasets, old (paper) models ===")
    print(old_common.round(1).to_string())
    print("\n=== 2. paper metric on common datasets, our models ===")
    print(new_common.round(1).to_string())
    print("\n=== 2. ours - old (model difference only) ===")
    print((new_common - old_common).round(1).to_string())

    rows = []
    for column in old.columns:
        a, b = old.loc[common, column], new.loc[common, column]
        diff = 100 * (b - a)
        rows.append({
            "encoder": column, "corr": np.corrcoef(a, b)[0, 1], "mean diff": diff.mean(),
            **{f"diff {t}": diff[types[common] == t].mean() for t in TYPES},
        })
    print("\n=== 3. raw score (x100) per dataset, ours - old, on common datasets ===")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
