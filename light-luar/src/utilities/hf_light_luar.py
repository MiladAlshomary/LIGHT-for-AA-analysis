"""Hugging Face (trust_remote_code) port of a trained LUAR / LIGHT-LUAR checkpoint.

Used to probe our models with the Holmes benchmark (holmes_evaluation_code), which
loads them through sentence-transformers. Follows the paper's export
(saving_transformer_model.py), but mirrors the current src/models/transformer.py:
SelfAttention has a LayerNorm (unless trained with --no_attn_layernorm), the baseline ("luar") has a single projection, and
--standardize_projection_input runs add a BatchNorm before each projection.

With sentence_transformer_support=True the forward returns (B, L, E) per-layer
episode embeddings (L=1 for the baseline), which MultiLUARsPooling reads via
all_layer_embeddings[:, layer, :]. A sentence of S tokens is split into S//32
"comments" of S/(S//32) tokens each, as in the paper's export (padded with masked
tokens when S is not divisible by S//32, where the paper's export crashed).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel


class LUARConfig(PretrainedConfig):
    model_type = "MultiLUARs"

    def __init__(
        self,
        embedding_size: int = 512,
        approach: str = "multiluar",
        transformer_name: str = "sentence-transformers/paraphrase-distilroberta-base-v1",
        standardize_projection_input: bool = False,
        attn_layer_norm: bool = True,
        sentence_transformer_support: bool = False,
        **kwargs,
    ):
        self.embedding_size = embedding_size
        self.approach = approach
        self.transformer_name = transformer_name
        self.standardize_projection_input = standardize_projection_input
        self.attn_layer_norm = attn_layer_norm
        self.sentence_transformer_support = sentence_transformer_support
        self.hidden_size = embedding_size
        super().__init__(**kwargs)


class SelfAttention(nn.Module):
    """Same as src/models/layers.py:SelfAttention."""

    def __init__(self, d_model=768, layer_norm=True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()

    def forward(self, k, q, v):
        k = self.layer_norm(k)
        q = self.layer_norm(q)
        v = self.layer_norm(v)

        d_k = q.size(-1)
        scores = torch.matmul(k, q.transpose(-2, -1)) / math.sqrt(d_k)
        p_attn = F.softmax(scores, dim=-1)

        return torch.matmul(p_attn, v)


class MultiLUARs(PreTrainedModel):
    config_class = LUARConfig

    def __init__(self, config):
        super().__init__(config)
        # Weights come from the exported state dict, so only the architecture is needed here.
        self.transformer = AutoModel.from_config(AutoConfig.from_pretrained(config.transformer_name))
        self.hidden_size = self.transformer.config.hidden_size
        num_layers = self.transformer.config.num_hidden_layers + 1

        self.attn_fn = SelfAttention(self.hidden_size, layer_norm=config.attn_layer_norm)
        if config.approach == "multiluar":
            self.layer_linear = nn.ModuleList(
                [nn.Linear(self.hidden_size, config.embedding_size) for _ in range(num_layers)]
            )
            if config.standardize_projection_input:
                self.projection_input_norm = nn.ModuleList(
                    [nn.BatchNorm1d(self.hidden_size, affine=False) for _ in range(num_layers)]
                )
        else:
            self.linear = nn.Linear(self.hidden_size, config.embedding_size)

        self.sentence_transformer_support = config.sentence_transformer_support

    def mean_pooling(self, token_embeddings, attention_mask):
        input_mask_expanded = repeat(attention_mask, 'b l -> b l d', d=self.hidden_size).type(token_embeddings.type())
        sum_embeddings = reduce(token_embeddings * input_mask_expanded, 'b l d -> b d', 'sum')
        sum_mask = torch.clamp(reduce(input_mask_expanded, 'b l d -> b d', 'sum'), min=1e-9)
        return sum_embeddings / sum_mask

    def episode_embedding(self, layer_hidden_state, attention_mask, B, E):
        comment_embeddings = self.mean_pooling(layer_hidden_state, attention_mask)
        comment_embeddings = rearrange(comment_embeddings, '(b e) l -> b e l', b=B, e=E)
        episode_embeddings = self.attn_fn(comment_embeddings, comment_embeddings, comment_embeddings)
        return reduce(episode_embeddings, 'b e l -> b l', 'max')

    def get_episode_embeddings(self, input_ids, attention_mask):
        """Returns (L, B, embedding_size): one embedding per projected layer (L=1 for the baseline)."""
        B, E, _ = attention_mask.shape
        input_ids = rearrange(input_ids, 'b e l -> (b e) l')
        attention_mask = rearrange(attention_mask, 'b e l -> (b e) l')
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_hidden_states=True,
        )

        if self.config.approach != "multiluar":
            episode_embeddings = self.episode_embedding(outputs['hidden_states'][-1], attention_mask, B, E)
            return self.linear(episode_embeddings).unsqueeze(0)

        all_layer_episode_embeddings = []
        for layer_idx, layer_hidden_state in enumerate(outputs['hidden_states']):
            episode_embeddings = self.episode_embedding(layer_hidden_state, attention_mask, B, E)
            if self.config.standardize_projection_input:
                episode_embeddings = self.projection_input_norm[layer_idx](episode_embeddings)
            all_layer_episode_embeddings.append(self.layer_linear[layer_idx](episode_embeddings))

        return torch.stack(all_layer_episode_embeddings, dim=0)

    def rearrange_inputs(self, input_ids, attention_mask):
        seq_length = input_ids.shape[1]
        batch_size = input_ids.shape[0]

        episode_length = int(seq_length / 32)

        if episode_length == 0:
            input_ids = input_ids.unsqueeze(1)
            attention_mask = attention_mask.unsqueeze(1)
        else:
            # The paper's export crashed here when seq_length is not a multiple of episode_length (e.g. the long
            # next-sentence-prediction / bridging-sentence inputs). Pad with masked tokens up to the next multiple;
            # batches that already divided evenly are unchanged.
            remainder = seq_length % episode_length
            if remainder:
                padding = episode_length - remainder
                input_ids = F.pad(input_ids, (0, padding), value=self.transformer.config.pad_token_id)
                attention_mask = F.pad(attention_mask, (0, padding), value=0)
            input_ids = input_ids.reshape(batch_size, episode_length, -1)
            attention_mask = attention_mask.reshape(batch_size, episode_length, -1)

        return input_ids, attention_mask

    def forward(self, input_ids, attention_mask, **kwargs):
        if self.sentence_transformer_support:
            input_ids, attention_mask = self.rearrange_inputs(input_ids, attention_mask)

        output = self.get_episode_embeddings(input_ids, attention_mask)

        if self.sentence_transformer_support:
            output = rearrange(output, 'l b e -> b l e')
            return output, output, output

        return output
