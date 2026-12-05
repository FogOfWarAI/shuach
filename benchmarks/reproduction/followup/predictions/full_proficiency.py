"""Train Kim's unmodified full-size model and evaluate all eligible held-out matches."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "predictions"))
from proficiency_author import ARCHIVE_SHA, OE_SHA, batches


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def run(archive, data, batch_size, epochs, device):
    for path, expected in ((archive, ARCHIVE_SHA), (data, OE_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected input: {path.name}")
    train, test, _, _ = batches(data, None, None)
    torch.manual_seed(1339)
    rng = np.random.default_rng(1339)
    with TemporaryDirectory() as tmp, ZipFile(archive) as z:
        for name in ("model", "train"):
            path = Path(tmp) / (name + ".py")
            path.write_bytes(z.read("prof_cong_SR_supp/" + path.name))
            mod = load(path)
            if name == "model":
                architecture = mod
        model = architecture.Model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.03)
        amp = device == "cuda"
        for pool in (train, test):
            for key in ("recent_champions", "recent_patches"):
                pool[key][~pool["recent_mask"]] = 201 if key == "recent_champions" else 98

        def scores():
            model.eval()
            predictions, swapped_error = [], []
            with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                for start in range(0, len(test["labels"]), batch_size):
                    b = {k: x[start : start + batch_size].to(device) for k, x in test.items()}
                    s = architecture.antisymmetric_logits(model, b).float()
                    if start == 0:
                        t = architecture.antisymmetric_logits(
                            model, architecture.swap_sides(b)
                        ).float()
                        swapped_error.append(float((s + t).abs().max()))
                    predictions.extend(s.sigmoid().cpu().tolist())
            y = test["labels"].numpy()
            return {
                "log_loss": log_loss(y, predictions),
                "auc": roc_auc_score(y, predictions),
                "accuracy": accuracy_score(y, np.asarray(predictions) >= 0.5),
                "side_swap_max_logit_error_first_batch": max(swapped_error),
            }

        initial = scores()
        step, trajectory = 0, []
        for epoch in range(epochs):
            model.train()
            permutation = rng.permutation(len(train["labels"]))
            for start in range(0, len(permutation), batch_size):
                ix = permutation[start : start + batch_size]
                b = mod.random_swap({k: v[ix].to(device) for k, v in train.items()})
                step += 1
                opt.param_groups[0]["lr"] = mod.learning_rate(step)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                    s = model(b)
                    loss = F.binary_cross_entropy_with_logits(s.float(), b["labels"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            trajectory.append({"epoch": epoch + 1, "step": step, **scores()})
            print(trajectory[-1], flush=True)
    return {
        "record": 12,
        "author_zip_sha256": ARCHIVE_SHA,
        "data_sha256": OE_SHA,
        "device": device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seed": 1339,
        "d_model": 384,
        "batch_size": batch_size,
        "original_warmup_steps": 5000,
        "initial_test": initial,
        "train_fixtures": len(train["labels"]),
        "test_fixtures": len(test["labels"]),
        "test_start": "2020-07-01",
        "evaluations": trajectory,
        "protocol": "Original full architecture, random side swap and learning rate; one local device, observed professional matches sampled without replacement per epoch.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    a.output.write_text(
        json.dumps(
            run(a.archive, a.data, a.batch_size, a.epochs, a.device), indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf8",
        newline="\n",
    )
