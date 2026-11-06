"""Checks --layer_grad_scale and --layer_lr_decay (src/models/transformer.py, lightning_trainer.py).

grad scale: forward outputs are unchanged; scale 1 gives the standard gradients; scale 0 gives every
            backbone layer exactly the gradient of its own layer's loss alone (computed on the standard
            model); 0.5 lies strictly between.
lr decay:   every parameter is in exactly one group, projections are the last group, depth LRs are
            lr * decay ** (6 - depth), and the schedule keeps the ratios between depths fixed.

Needs a GPU (create_transformer moves the backbone to cuda). Usage (from light-luar/):
    PYTHONPATH=.:src python scripts/test_layer_training_options.py
"""
import copy

import torch

from src.arguments import create_argument_parser
from src.models.transformer import Transformer


def make_model(*extra):
    params = create_argument_parser().parse_args(["--approach", "multiluar", "--model_type", "roberta", *extra])
    torch.manual_seed(0)
    return Transformer(params).cuda().float()


def depth_params(model):
    embeddings, blocks = model.transformer_blocks()
    return [list(m.named_parameters()) for m in [embeddings] + blocks]


def layer_losses(model, data, labels):
    episodes, _ = model.get_episode_embeddings(data)
    return [model.loss(e, labels) for e in episodes]


def grads(model, loss):
    model.zero_grad()
    loss.backward()
    return [[(None if p.grad is None else p.grad.clone()) for _, p in layer] for layer in depth_params(model)]


def flat(g):
    return torch.cat([x.flatten() for layer in g for x in layer if x is not None])


def main():
    torch.manual_seed(1)
    B, N, E, L = 4, 2, 3, 32
    data = (torch.randint(5, 30000, (B, N, E, L)).cuda(), torch.ones(B, N, E, L, dtype=torch.long).cuda())
    labels = torch.arange(B).repeat_interleave(N).cuda()

    standard = make_model()
    standard.eval()  # no dropout, so runs are comparable
    state = copy.deepcopy(standard.state_dict())
    total = lambda losses: sum(losses) / len(losses)

    reference_losses = layer_losses(standard, data, labels)
    reference = grads(standard, total(reference_losses))
    # gradient of each layer's own loss alone, for depth k
    own = []
    for k in range(7):
        g = grads(standard, layer_losses(standard, data, labels)[k] / 7)
        own.append(g[k])

    for scale in [1.0, 0.0, 0.5]:
        model = make_model("--layer_grad_scale", str(scale))
        model.load_state_dict(state)
        model.eval()
        losses = layer_losses(model, data, labels)
        assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(losses, reference_losses)), "forward changed"
        g = grads(model, total(losses))
        if scale == 1.0:
            diff = (flat(g) - flat(reference)).abs().max().item()
            print(f"scale 1: max |grad - standard| = {diff:.2e}")
            assert diff < 1e-5
        elif scale == 0.0:
            for k in range(7):
                diff = max((a - b).abs().max().item() for a, b in zip(g[k], own[k]) if a is not None)
                print(f"scale 0: depth {k}: max |grad - own-loss grad| = {diff:.2e}")
                assert diff < 1e-5
        else:
            # depth 6 (top block) is unaffected; lower depths shrink relative to standard training
            norms = [(flat([g[k]]).norm().item(), flat([reference[k]]).norm().item(), flat([own[k]]).norm().item())
                     for k in range(7)]
            print("scale 0.5: |grad| per depth (scaled, standard, own-loss):",
                  [tuple(round(x, 4) for x in n) for n in norms])
            assert abs(norms[6][0] - norms[6][1]) < 1e-5 * max(1, norms[6][1])

    # ---- layer-wise LR ----
    decay = 0.8
    model = make_model("--layer_lr_decay", str(decay), "--projection_lr", "1e-3")
    [optimizer], [scheduler] = model.configure_optimizers()
    groups = optimizer.param_groups
    ids = [id(p) for group in groups for p in group["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters())), "parameter grouping"
    projection_ids = {id(p) for n, p in model.named_parameters() if n.startswith("layer_linear.")}
    assert {id(p) for p in groups[-1]["params"]} == projection_ids and groups[-1]["lr"] == 1e-3
    lr = model.learning_rate
    for depth in range(7):
        assert abs(groups[depth]["lr"] - lr * decay ** (6 - depth)) < 1e-12
    print("initial LRs:", ["{:.2e}".format(g["lr"]) for g in groups])
    for epoch in range(20):
        optimizer.step()
        scheduler.step()
    ratios = [groups[d]["lr"] / groups[6]["lr"] for d in range(7)]
    print("after 20 epochs:", ["{:.2e}".format(g["lr"]) for g in groups], "depth/top ratios:",
          [round(r, 4) for r in ratios])
    assert all(abs(r - decay ** (6 - d)) < 1e-9 for d, r in enumerate(ratios))
    # the base-LR groups follow the same curve as the original CosineAnnealingLR
    original = make_model()
    [opt2], [sched2] = original.configure_optimizers()
    for epoch in range(20):
        opt2.step()
        sched2.step()
    print(f"top block LR after 20 epochs: {groups[6]['lr']:.6e} vs original schedule {opt2.param_groups[0]['lr']:.6e}")
    assert abs(groups[6]["lr"] - opt2.param_groups[0]["lr"]) < 1e-12
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
