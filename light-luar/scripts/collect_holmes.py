"""Summarises the FlashHolmes probing runs (slurm/holmes.sbatch) as in the paper's
Figures 2 and 3 and puts them next to the paper's numbers.

The paper's cells come from the Holmes explorer app (github Holmes-Benchmark/holmes-tools,
explorer.py + utils.get_rankings), fed with the per-layer results_flash-holmes.csv files;
paper_metric() reproduces Figure 3 exactly from the original May-2025 result files. It:
  - joins our encoders to the FlashHolmes leaderboard (train portion 1/32), filling every
    leaderboard dataset we have no result for with a score of 0 (so it ranks near last);
  - ranks all models jointly per dataset (rank method="max"), skipping the first
    leaderboard model (explorer uses columns[6:]);
  - min-max normalises each model's ranks over datasets (per column, not per dataset);
  - averages per phenomenon type, x100.

Simpler variants, computed only over datasets we have results for:
    mwr_alone: each of our encoders is ranked against the leaderboard LMs only.
    mwr_joint: our 8 encoders are added to the leaderboard together, so they also
               compete with each other.

Usage (from light-luar/):
    python scripts/collect_holmes.py [--luar reddit_luar] [--light reddit_light]
"""
import argparse
import os

import pandas as pd

# Repo root (this file is light-luar/scripts/<name>.py); LIGHT_DATA overrides the data location.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIGHT_DATA = os.environ.get("LIGHT_DATA", f"{REPO}/LIGHT-data")
HOLMES = f"{LIGHT_DATA}/holmes"
TYPES = ["morphology", "syntax", "semantics", "discourse", "reasoning"]
FLASH_PORTION = 1 / 32
META = ["linguistic subfield", "linguistic phenomena", "probe type", "train portion", "probe"]

# Figure 3 of the paper (LUAR and LIGHT-LUAR trained on Reddit); reasoning is not reported.
PAPER = pd.DataFrame(
    {
        "LUAR": [70.0, 28.1, 12.9, 15.8],
        "L0": [11.0, 14.9, 13.7, 20.8],
        "L1": [19.4, 30.2, 21.1, 12.2],
        "L2": [25.2, 33.9, 19.2, 11.0],
        "L3": [37.3, 32.9, 19.5, 20.5],
        "L4": [40.8, 30.4, 18.5, 20.2],
        "L5": [35.1, 27.3, 16.8, 19.7],
        "L6": [28.4, 21.7, 20.0, 19.9],
    },
    index=TYPES[:4],
)


def load_scores(luar, light):
    """Mean score over seeds per probing dataset, one column per encoder (LUAR, L0..L6)."""
    runs = {"LUAR": (luar, 0)} | {f"L{k}": (light, k) for k in range(7)}
    columns = {}
    for column, (experiment_id, layer) in runs.items():
        path = f"{HOLMES}/runs/{experiment_id}/layer_{layer}/results/results_flash-holmes.csv"
        if not os.path.exists(path):
            print(f"[collect] missing {path}")
            continue
        results = pd.read_csv(path)
        columns[column] = results.groupby("probing_dataset")["score"].mean()
        print(f"[collect] {column}: {experiment_id} layer {layer}, {len(columns[column])} probing datasets, "
              f"{results.groupby('probing_dataset').size().lt(5).sum()} with <5 seeds")
    return pd.DataFrame(columns)


def winning_rates(ours, leaderboard, joint):
    """Per-dataset winning rate (%) of each of our encoders."""
    rates = {}
    for column in ours.columns:
        opponents = leaderboard.copy()
        if joint:
            opponents = opponents.join(ours.drop(columns=column))
        mine = ours[column]
        beaten = opponents.lt(mine, axis=0).sum(axis=1)
        rates[column] = 100 * beaten / opponents.notna().sum(axis=1)
    return pd.DataFrame(rates)


def paper_metric(ours, board):
    """Replicates holmes-tools explorer.py on our seed-mean scores (see module docstring)."""
    raw = board.reset_index()[["probing dataset", "linguistic phenomena", "probe type", "probe", "linguistic subfield"]
                              + [c for c in board.columns if c not in META]]
    raw = raw.join(ours, on="probing dataset").fillna(0.0)
    models = raw.columns[6:]
    ranks = raw[models].rank(axis=1, method="max", ascending=True)
    ranks = (ranks - ranks.min()) / (ranks.max() - ranks.min())
    return 100 * ranks[ours.columns].groupby(raw["linguistic subfield"]).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--luar", default="reddit_luar")
    parser.add_argument("--light", default="reddit_light")
    args = parser.parse_args()

    board = pd.read_csv(f"{HOLMES}/data/flash-holmes.csv", index_col=0)
    board = board[(board["train portion"] - FLASH_PORTION).abs() < 1e-9].set_index("probing dataset")
    types = board["linguistic subfield"]
    leaderboard = board.drop(columns=META)

    ours = load_scores(args.luar, args.light)
    paper = paper_metric(ours, board).reindex(TYPES)
    shared = ours.index.intersection(leaderboard.index)
    print(f"[collect] {len(shared)} probing datasets have both our scores and leaderboard scores "
          f"({len(ours.index.difference(leaderboard.index))} of ours are not on the leaderboard)")
    ours, leaderboard, types = ours.loc[shared], leaderboard.loc[shared], types.loc[shared]
    print("[collect] datasets per type:", types.value_counts().to_dict())

    print(f"\n=== paper_metric (explorer pipeline, as in the paper; "
          f"{len(board) - len(shared)} leaderboard datasets without our results count as 0) ===")
    print(paper.round(1).to_string())
    print("delta vs paper (ours - paper):")
    print((paper.loc[PAPER.index, PAPER.columns] - PAPER).round(1).to_string())
    os.makedirs(f"{HOLMES}/summary", exist_ok=True)
    paper.to_csv(f"{HOLMES}/summary/{args.light}_paper_metric.csv")

    tables = {
        "raw score (mean F1/Pearson x100)": 100 * ours,
        "mwr_alone": winning_rates(ours, leaderboard, joint=False),
        "mwr_joint": winning_rates(ours, leaderboard, joint=True),
    }
    os.makedirs(f"{HOLMES}/summary", exist_ok=True)
    for name, per_dataset in tables.items():
        table = per_dataset.groupby(types).mean().reindex(TYPES)
        print(f"\n=== {name} ===")
        print(table.round(1).to_string())
        table.to_csv(f"{HOLMES}/summary/{args.light}_{name.split()[0]}.csv")
        if name.startswith("mwr"):
            print("delta vs paper (ours - paper):")
            print((table.loc[PAPER.index, PAPER.columns] - PAPER).round(1).to_string())
            light = table[[f"L{k}" for k in range(7)]]
            figure2 = pd.DataFrame({
                "LUAR": table["LUAR"], "best LIGHT": light.max(axis=1), "best layer": light.idxmax(axis=1),
                "paper LUAR": PAPER["LUAR"], "paper best LIGHT": PAPER.drop(columns="LUAR").max(axis=1),
                "paper best layer": PAPER.drop(columns="LUAR").idxmax(axis=1),
            })
            print("Figure 2 (best layer per type):")
            print(figure2.round(1).to_string())

    print("\n=== paper (Figure 3) ===")
    print(PAPER.to_string())
    per_dataset = pd.concat({"score": ours, "mwr_alone": tables["mwr_alone"]}, axis=1)
    per_dataset.insert(0, "type", types)
    per_dataset.to_csv(f"{HOLMES}/summary/{args.light}_per_dataset.csv")


if __name__ == "__main__":
    main()
