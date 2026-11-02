"""Prints the LUAR rows of Table 1 from the evaluation results, next to the paper's numbers.

Reads <output_path>/<experiment_id>/results/test_<dataset>.json written by
LightningTrainer.on_test_epoch_end. Usage (from light-luar/):
    python scripts/collect_table1.py [--csv table1.csv] [--extra TAG=LABEL ...]
--extra adds a row per eval set for runs named <train>_<TAG> (e.g. amazon_light_stdprox0.3),
which have no paper numbers:
    python scripts/collect_table1.py --extra "light_stdprox0.3=LIGHT+sparse"
"""
import argparse
import configparser
import json
import os

DATASETS = [("raw_all", "reddit", "Reddit"), ("raw_amazon", "amazon", "Amazon"), ("pan_paragraph", "fanfic", "Fanfic")]
MODELS = [("light", "LIGHT-LUAR"), ("luar", "LUAR")]

# Table 1 of the paper: PAPER[(eval, model)][train] = (R@8, MRR)
PAPER = {
    ("Reddit", "LIGHT-LUAR"): {"Reddit": (67.87, 53.31), "Amazon": (26.92, 18.03), "Fanfic": (21.11, 14.32)},
    ("Reddit", "LUAR"):       {"Reddit": (69.67, 54.78), "Amazon": (22.67, 14.65), "Fanfic": (14.61, 9.49)},
    ("Amazon", "LIGHT-LUAR"): {"Reddit": (72.63, 60.74), "Amazon": (84.68, 72.65), "Fanfic": (56.69, 44.36)},
    ("Amazon", "LUAR"):       {"Reddit": (71.84, 58.51), "Amazon": (82.54, 68.99), "Fanfic": (37.12, 26.39)},
    ("Fanfic", "LIGHT-LUAR"): {"Reddit": (43.26, 33.96), "Amazon": (39.21, 29.98), "Fanfic": (51.78, 44.33)},
    ("Fanfic", "LUAR"):       {"Reddit": (42.50, 32.30), "Amazon": (34.56, 25.04), "Fanfic": (55.38, 45.07)},
}


def output_path():
    config = configparser.ConfigParser()
    config.read(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "file_config.ini"))
    return config["Experiment_Paths"]["output_path"]


def load(out_dir, train_short, tag, eval_name):
    path = os.path.join(out_dir, f"{train_short}_{tag}", "results", f"test_{eval_name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        r = json.load(f)
    return 100 * r["test_R@8"], 100 * r["test_MRR"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="Optionally also write the rows to this CSV file")
    parser.add_argument("--extra", nargs="*", default=[], metavar="TAG=LABEL",
                        help="Extra model rows: runs named <train>_<TAG>, printed as LABEL")
    args = parser.parse_args()
    out_dir = output_path()
    models = MODELS + [tuple(e.split("=", 1)) for e in args.extra]
    width = max(len(model) for _, model in models) + 2

    rows = []
    header = f"{'Eval':<8}{'Model':<{width}}" + "".join(f"{'train=' + t:>28}" for _, _, t in DATASETS)
    print(header)
    print(f"{'':<{8 + width}}" + "".join(f"{'R@8 (paper)':>14}{'MRR (paper)':>14}" for _ in DATASETS))
    for eval_name, _, eval_title in DATASETS:
        for tag, model in models:
            line = f"{eval_title:<8}{model:<{width}}"
            for _, train_short, train_title in DATASETS:
                ours = load(out_dir, train_short, tag, eval_name)
                paper = PAPER.get((eval_title, model), {}).get(train_title, (None, None))
                for i in range(2):
                    cell = "-" if ours is None else f"{ours[i]:.2f}"
                    if paper[i] is not None:
                        cell += f" ({paper[i]:.2f})"
                    line += f"{cell:>14}"
                rows.append([eval_title, model, train_title,
                             *(ours if ours else (None, None)), *paper])
            print(line)

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["eval", "model", "train", "R@8", "MRR", "paper_R@8", "paper_MRR"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
