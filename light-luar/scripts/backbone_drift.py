"""How much did authorship training change each backbone layer?

Compares the transformer inside each exported model (LIGHT-data/holmes/models/<exp>) with the
original sentence-transformers/paraphrase-distilroberta-base-v1, per layer k = 0..6
(0 = embedding output, k >= 1 = transformer block k, matching LIGHT's layer_linear[k]):

  weight_change   ||W - W0|| / ||W0|| over all parameters of that layer
  cka_cumulative  linear CKA between trained and original hidden_states[k] on the same text
                  (reflects changes in layer k and every layer below it)
  cka_block       linear CKA between trained block k and original block k, both fed the
                  ORIGINAL hidden_states[k-1] (isolates the change made in block k itself)
CKA is computed on token vectors (padding excluded) and on mean-pooled text vectors, 1 = unchanged.

Text: Reddit test-query comments (in-domain) and FlashHolmes sentences (general English),
truncated to 32 tokens as in training.

Usage (from light-luar/): python scripts/backbone_drift.py [--n_texts 2000]
"""
import argparse
import ast
import glob
import json
import os
import random

import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

# Repo root (this file is light-luar/scripts/<name>.py); LIGHT_DATA overrides the data location.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIGHT_DATA = os.environ.get("LIGHT_DATA", f"{REPO}/LIGHT-data")
HOLMES = f"{LIGHT_DATA}/holmes"
BACKBONE = "sentence-transformers/paraphrase-distilroberta-base-v1"
EXPERIMENTS = ["reddit_luar", "reddit_light", "reddit_light_stdprox0.3", "reddit_luar_noln", "reddit_light_noln", "reddit_light_noln_gs0_lrd0.8", "reddit_light_noln_gs0.5_lrd0.8"]


def reddit_texts(n, seed=0):
    texts = []
    with open(f"{LIGHT_DATA}/processed/raw_all/test_queries.jsonl") as f:
        for line in f:
            texts.extend(t for t in json.loads(line)["syms"] if len(t.split()) >= 5)
            if len(texts) >= 20 * n:
                break
    return random.Random(seed).sample(texts, n)


def holmes_texts(n, seed=0):
    texts = []
    # inputs are stringified tuples, e.g. "('Who should Derek hug?',)"; take the first sentence
    for path in sorted(glob.glob(f"{HOLMES}/data/flash-holmes/*/samples.csv")):
        inputs = pd.read_csv(path, usecols=["inputs"], nrows=50)["inputs"].dropna()
        for value in inputs:
            try:
                first = ast.literal_eval(value)[0]
            except (ValueError, SyntaxError, IndexError, TypeError):
                continue
            if isinstance(first, str) and len(first.split()) >= 4:
                texts.append(first)
    return random.Random(seed).sample(texts, min(n, len(texts)))


def linear_cka(x, y):
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    return ((y.T @ x).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm())).item()


def layer_params(model, k):
    prefix = "embeddings." if k == 0 else f"encoder.layer.{k - 1}."
    return {n: p for n, p in model.named_parameters() if n.startswith(prefix)}


@torch.no_grad()
def hidden_states(model, batch):
    return model(**batch, output_hidden_states=True).hidden_states


@torch.no_grad()
def block_outputs(model, original_states, batch):
    """Output of each block k >= 1 of `model`, fed the original model's hidden_states[k-1]."""
    mask = model.get_extended_attention_mask(batch["attention_mask"], batch["input_ids"].shape)
    return [model.encoder.layer[k - 1](original_states[k - 1], attention_mask=mask)[0]
            for k in range(1, len(original_states))]


def compare(states, reference, attention_mask, sample_tokens):
    keep = attention_mask.bool()
    pooled = lambda h: (h * attention_mask[..., None]).sum(1) / attention_mask.sum(1, keepdim=True)
    return linear_cka(states[keep][sample_tokens], reference[keep][sample_tokens]), \
        linear_cka(pooled(states), pooled(reference))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_texts", type=int, default=2000)
    parser.add_argument("--max_tokens", type=int, default=10000)
    args = parser.parse_args()
    torch.manual_seed(0)

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    original = AutoModel.from_pretrained(BACKBONE).eval()
    corpora = {"reddit": reddit_texts(args.n_texts), "holmes": holmes_texts(args.n_texts)}
    batches = {name: tokenizer(texts, max_length=32, truncation=True, padding="max_length", return_tensors="pt")
               for name, texts in corpora.items()}
    original_states = {name: hidden_states(original, batch) for name, batch in batches.items()}
    samples = {name: torch.randperm(int(batch["attention_mask"].sum()))[:args.max_tokens]
               for name, batch in batches.items()}
    print({name: len(texts) for name, texts in corpora.items()})

    rows = []
    for experiment in EXPERIMENTS:
        weights = load_file(f"{HOLMES}/models/{experiment}/model.safetensors")
        trained = AutoModel.from_pretrained(BACKBONE).eval()
        missing, unexpected = trained.load_state_dict(
            {k[len("transformer."):]: v for k, v in weights.items() if k.startswith("transformer.")}, strict=False)
        assert not unexpected and all("pooler" in k for k in missing), (missing, unexpected)
        for name, batch in batches.items():
            states = hidden_states(trained, batch)
            blocks = [None] + block_outputs(trained, original_states[name], batch)
            for k in range(len(states)):
                old, new = layer_params(original, k), layer_params(trained, k)
                change = (sum(((new[n] - old[n]) ** 2).sum() for n in old) ** .5
                          / sum((old[n] ** 2).sum() for n in old) ** .5).item()
                tok, pool = compare(states[k], original_states[name][k], batch["attention_mask"], samples[name])
                row = dict(experiment=experiment, text=name, layer=k, weight_change=change,
                           cka_cumulative_tok=tok, cka_cumulative_pool=pool)
                if k > 0:
                    row["cka_block_tok"], row["cka_block_pool"] = compare(
                        blocks[k], original_states[name][k], batch["attention_mask"], samples[name])
                rows.append(row)
        print(f"[drift] {experiment} done")

    table = pd.DataFrame(rows)
    os.makedirs(f"{HOLMES}/summary", exist_ok=True)
    table.to_csv(f"{HOLMES}/summary/backbone_drift.csv", index=False)
    pd.set_option("display.width", 250)
    for column in ["weight_change", "cka_cumulative_tok", "cka_cumulative_pool", "cka_block_tok", "cka_block_pool"]:
        frame = table if column == "weight_change" else table
        pivot = frame.pivot_table(index=["experiment", "text"] if column != "weight_change" else "experiment",
                                  columns="layer", values=column)
        print(f"\n=== {column} ===")
        print(pivot.round(3).to_string())


if __name__ == "__main__":
    main()
