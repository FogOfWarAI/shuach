"""Run the five roster follow-ups on the frozen primary hero benchmark splits."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from gamematch.data.heroes import SOURCES, prepare
from gamematch.evaluation.binary import binary_metrics
from gamematch.models.compositions import NeuralCounterTable
from gamematch.models.heroes import make_model
from gamematch.runner import TrainConfig, as_tensor_data, set_seed

MODELS = ("signed_hero", "gae", "nrt", "nct", "set_transformer")
CONFIG = TrainConfig(epochs=30, patience=5, batch_size=2048)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    tmp.replace(path)


def partition_digest(records):
    digest = hashlib.sha256()
    for row, group, label in zip(records.row_ids, records.groups, records.labels):
        digest.update(f"{row}\t{group}\t{int(label)}\n".encode())
    return digest.hexdigest()


def probability(model, x, base=None):
    if base is None:
        return model(x).sigmoid()
    return (base(x).sigmoid() + model(x)).clamp(1e-7, 1 - 1e-7)


class BatchIndices:
    """Vectorized fetch, preserving the primary DataLoader's CPU shuffle/seed behavior."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitems__(self, indices):
        return torch.as_tensor(indices)


def fit(name, seed, data, size, device, out):
    set_seed(seed, CONFIG.threads)
    stages = [("nrt", 15), ("nct", 15)] if name == "nct" else [(name, CONFIG.epochs)]
    base = None
    history = []
    x, y = data["train"]
    valid_x, valid_y = data["valid"]
    valid_y = valid_y.cpu().numpy()
    loader = DataLoader(
        BatchIndices(len(y)),
        batch_size=CONFIG.batch_size,
        shuffle=True,
        collate_fn=torch.as_tensor,
        generator=torch.Generator().manual_seed(seed),
    )
    for stage, cap in stages:
        if stage == "nct":
            model = NeuralCounterTable(size, CONFIG.hidden_dim).to(device)
        else:
            model = make_model(stage, size, CONFIG.embedding_dim, CONFIG.hidden_dim).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay
        )
        best, stale, state = float("inf"), 0, None
        for epoch in range(1, cap + 1):
            model.train()
            for indices in loader:
                indices = indices.to(device)
                xb, yb = x[indices], y[indices]
                optimizer.zero_grad(set_to_none=True)
                if stage == "nct":
                    with torch.no_grad():
                        baseline = base(xb).sigmoid()
                    loss = model.loss(xb, yb, baseline)
                elif stage == "nrt":
                    loss = F.mse_loss(model(xb).sigmoid(), yb)
                else:
                    loss = F.binary_cross_entropy_with_logits(model(xb), yb)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                p = torch.cat(
                    [probability(model, t, base) for t in valid_x.split(CONFIG.batch_size)]
                )
            valid_loss = binary_metrics(valid_y, p.cpu().numpy())["log_loss"]
            history.append(dict(stage=stage, epoch=epoch, valid_nll=valid_loss))
            if valid_loss < best:
                best, stale, selected = valid_loss, 0, epoch
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale == CONFIG.patience:
                    break
        model.load_state_dict(state)
        model.eval()
        torch.save({"stage": stage, "epoch": selected, "state_dict": state}, out / (stage + ".pt"))
        if stage == "nrt" and name == "nct":
            base = model.requires_grad_(False)
    test_x, test_y = data["test"]
    with torch.no_grad():
        p = torch.cat([probability(model, t, base) for t in test_x.split(CONFIG.batch_size)])
    p = p.cpu().numpy()
    np.save(out / "probabilities.npy", p, allow_pickle=False)
    return dict(
        model=name,
        seed=seed,
        validation_history=history,
        metrics=binary_metrics(test_y.cpu().numpy(), p),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--datasets", choices=tuple(SOURCES), nargs="+", default=list(SOURCES))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for dataset in args.datasets:
        dest = args.output / dataset
        dest.mkdir(parents=True, exist_ok=True)
        splits, vocab, manifest = prepare(dataset, args.data, "final", 0)
        manifest["sources"] = [{**s, "path": Path(s["path"]).name} for s in manifest["sources"]]
        manifest["partition_sha256"] = {k: partition_digest(v) for k, v in splits.items()}
        manifest["torch"] = str(torch.__version__)
        manifest["device"] = args.device
        manifest["hardware"] = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
        manifest_path = dest / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"Dataset or runtime changed for {dataset}")
        save(manifest_path, manifest)
        np.savez_compressed(
            dest / "test.npz",
            row_id=splits["test"].row_ids,
            group=splits["test"].groups,
            y=splits["test"].labels,
        )
        data = {
            k: tuple(t.to(args.device) for t in as_tensor_data(v, vocab).tensors)
            for k, v in splits.items()
        }
        for name in args.models:
            for seed in range(5):
                out = dest / name / str(seed)
                out.mkdir(parents=True, exist_ok=True)
                if (out / "result.json").exists():
                    continue
                print(dataset, name, seed, flush=True)
                save(out / "result.json", fit(name, seed, data, vocab.size, args.device, out))


if __name__ == "__main__":
    main()
