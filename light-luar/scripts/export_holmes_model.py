"""Exports a trained LUAR / LIGHT-LUAR Lightning checkpoint as a trust_remote_code
Hugging Face model, so holmes_evaluation_code can load it through LUAR_MODEL_PATH.

Usage (from light-luar/, with the training venv):
    python scripts/export_holmes_model.py <checkpoint.ckpt> <output_dir> [--verify]

--verify (needs a GPU) rebuilds the training model from the checkpoint and checks
that the export gives the same per-layer episode embeddings on a real-shaped batch.
"""
import argparse
import os
import shutil
import sys

import torch
from transformers import AutoTokenizer

LUAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LUAR, os.path.join(LUAR, "src")]

from src.utilities import hf_light_luar  # noqa: E402
from src.utilities.hf_light_luar import LUARConfig, MultiLUARs  # noqa: E402

TRANSFORMER_NAMES = {"roberta": "sentence-transformers/paraphrase-distilroberta-base-v1"}


def export(checkpoint_path, output_dir):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    params = checkpoint["hyper_parameters"]["params"]

    config = LUARConfig(
        embedding_size=params.embedding_dim,
        approach=params.approach,
        transformer_name=TRANSFORMER_NAMES[params.model_type],
        standardize_projection_input=getattr(params, "standardize_projection_input", False),
        attn_layer_norm=not getattr(params, "no_attn_layernorm", False),
        auto_map={
            "AutoConfig": "hf_light_luar.LUARConfig",
            "AutoModel": "hf_light_luar.MultiLUARs",
        },
    )
    model = MultiLUARs(config)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    model.save_pretrained(output_dir)
    shutil.copy(hf_light_luar.__file__, os.path.join(output_dir, "hf_light_luar.py"))
    AutoTokenizer.from_pretrained(config.transformer_name).save_pretrained(output_dir)
    # The Holmes venv pins an older `tokenizers` that cannot parse this file; it rebuilds it from vocab/merges.
    os.remove(os.path.join(output_dir, "tokenizer.json"))
    print(f"[export] {params.experiment_id} ({params.approach}) -> {output_dir}")
    return model, checkpoint_path


@torch.no_grad()
def verify(model, checkpoint_path):
    from src.arguments import create_argument_parser
    from src.models.transformer import Transformer

    # Older checkpoints predate some arguments (e.g. --sparsity_lambda), so start from the current defaults.
    params = create_argument_parser().parse_args([])
    vars(params).update(vars(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["hyper_parameters"]["params"]))
    reference = Transformer.load_from_checkpoint(checkpoint_path, map_location="cuda", params=params).cuda().eval()
    model = model.cuda()

    tokenizer = AutoTokenizer.from_pretrained(model.config.transformer_name)
    texts = [f"This is comment number {i}, written in some style or other." * (1 + i % 3) for i in range(2 * 3 * 4)]
    tokens = tokenizer(texts, padding="max_length", truncation=True, max_length=32, return_tensors="pt")
    # Training batches are (batch, num_sample_per_author, episode_length, tokens).
    input_ids = tokens["input_ids"].reshape(2, 3, 4, 32).cuda()
    attention_mask = tokens["attention_mask"].reshape(2, 3, 4, 32).cuda()

    with torch.autocast("cuda", dtype=torch.float16):
        expected = reference.get_episode_embeddings([input_ids, attention_mask])[0]
        if model.config.approach != "multiluar":
            expected = expected[0].unsqueeze(0)
        actual = model.get_episode_embeddings(input_ids.reshape(6, 4, 32), attention_mask.reshape(6, 4, 32))

    cosine = torch.nn.functional.cosine_similarity(expected.float(), actual.float(), dim=-1)
    print(f"[verify] shapes {tuple(expected.shape)} vs {tuple(actual.shape)}, min cosine {cosine.min().item():.6f}")
    assert cosine.min().item() > 0.999, "exported model does not match the training model"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output_dir")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    model, checkpoint_path = export(args.checkpoint, args.output_dir)
    if args.verify:
        verify(model, checkpoint_path)
