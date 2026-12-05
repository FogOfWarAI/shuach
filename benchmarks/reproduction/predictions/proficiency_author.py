"""Run Kim's published Research Square model on actual side/patch histories."""

import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict, deque
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from torch.nn import functional as F

ARCHIVE_SHA = "8d4ead95b0f3f52baa876d28df8ecef013bf1eb9c91726c8acbdb157ec98f6db"
OE_SHA = "dd5d01b8fc84ca4e9c788eab942f73bf9a580be542a2ef6041dbf03733e80a7c"


def batches(file, train_count=512, test_count=128):
    cols = ["gameid", "date", "side", "team", "player", "position", "champion", "patch", "result"]
    data = (
        pd.read_csv(file, usecols=cols, dtype={"patch": str})
        .dropna()
        .sort_values(["date", "gameid"])
    )
    champs = {v: i for i, v in enumerate(sorted(data.champion.unique()))}
    patches = {v: i for i, v in enumerate(sorted(data.patch.unique()))}
    roles = {v: i for i, v in enumerate(["top", "jng", "mid", "bot", "sup"])}
    history = defaultdict(lambda: deque(maxlen=32))
    train, test = [], []
    for day, block in data.groupby(data.date.str[:10], sort=True):
        staged = []
        for _, g in block.groupby("gameid", sort=False):
            if (
                len(g) != 10
                or g.player.nunique() != 10
                or g.patch.nunique() != 1
                or g.result.nunique() != 2
            ):
                continue
            order = g.assign(
                sideid=g.side.map({"Blue": 0, "Red": 1}), roleid=g.position.map(roles)
            ).sort_values(["sideid", "roleid"])
            if (
                order[["sideid", "roleid"]].isna().any().any()
                or len(order.drop_duplicates(["sideid", "roleid"])) != 10
            ):
                continue
            current = [champs[z] for z in order.champion]
            patch = patches[g.patch.iloc[0]]
            hist = np.zeros((10, 32, 5), dtype=np.uint16)
            hist[:, :, :] = [len(champs), len(patches), 5, 2, 0]
            mask = np.zeros((10, 32), dtype=bool)
            for i, (p, y) in enumerate(zip(order.player, order.result)):
                previous = history[p]
                if previous:
                    hist[i, -len(previous) :] = previous
                    mask[i, -len(previous) :] = True
                staged.append((p, (current[i], patch, i % 5, i // 5, int(y))))
            target = train if day < "2020-07-01" else test
            target.append((current, patch, hist, mask, int(order.result.iloc[0])))
        for p, entry in staged:
            history[p].append(entry)

    def select(rows, k):
        idx = np.arange(len(rows)) if k is None else np.linspace(0, len(rows) - 1, k, dtype=int)
        current, patches, hist, mask, y = zip(*(rows[i] for i in idx))
        past = np.array(hist)
        batch = {
            "current_champions": torch.tensor(np.array(current), dtype=torch.long),
            "current_patch": torch.tensor(patches),
            "recent_mask": torch.tensor(np.array(mask)),
            "labels": torch.tensor(y, dtype=torch.float32),
        }
        for i, name in enumerate(("champions", "patches", "roles", "sides", "results")):
            batch["recent_" + name] = torch.tensor(past[:, :, :, i].astype(np.int64))
        return batch

    return select(train, train_count), select(test, test_count), len(champs), len(patches)


def run(zipfile, data):
    if (
        hashlib.sha256(zipfile.read_bytes()).hexdigest() != ARCHIVE_SHA
        or hashlib.sha256(data.read_bytes()).hexdigest() != OE_SHA
    ):
        raise ValueError("expected specified author zip and match data")
    train, test, n, m = batches(data)
    with TemporaryDirectory() as tmp, ZipFile(zipfile) as z:
        file = Path(tmp) / "model.py"
        file.write_bytes(z.read("prof_cong_SR_supp/model.py"))
        spec = importlib.util.spec_from_file_location("supplementary_model", file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        torch.manual_seed(1339)
        original = mod.Model()
        check = {k: v[:2] for k, v in train.items()}
        logits = mod.antisymmetric_logits(original, check)
        F.binary_cross_entropy_with_logits(logits, check["labels"]).backward()
        check_loss = F.binary_cross_entropy_with_logits(logits, check["labels"]).item()
        original_count = sum(p.numel() for p in original.parameters())
        del original
        torch.manual_seed(1339)
        model = mod.Model(champions=n, patches=m, d_model=32)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        rng = np.random.default_rng(1339)
        for _ in range(3):
            for idx in np.array_split(rng.permutation(len(train["labels"])), 32):
                b = {k: v[idx] for k, v in train.items()}
                opt.zero_grad()
                out = mod.antisymmetric_logits(model, b)
                F.binary_cross_entropy_with_logits(out, b["labels"]).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            prob = torch.cat(
                [
                    mod.antisymmetric_logits(
                        model, {k: v[i : i + 16] for k, v in test.items()}
                    ).sigmoid()
                    for i in range(0, 128, 16)
                ]
            ).numpy()
    return {
        "record": 12,
        "author_zip_sha256": ARCHIVE_SHA,
        "dataset_sha256": OE_SHA,
        "full_width_forward_backward": {
            "width": 384,
            "matches": 2,
            "parameters": original_count,
            "loss": check_loss,
        },
        "trained": {
            "width": 32,
            "heads": 8,
            "history_layers": 3,
            "lineup_layers": 4,
            "history_length": 32,
            "train_games": 512,
            "test_games": 128,
            "seed": 1339,
            "cutoff": "2020-07-01",
            "epochs": 3,
            "test_log_loss": float(log_loss(test["labels"], prob)),
            "constant_log_loss": float(
                log_loss(test["labels"], np.repeat(train["labels"].mean().item(), 128))
            ),
        },
        "difference": "Professional Oracle's Elixir history with observed patches and sides substitutes for restricted 321M game corpus. Original supplementary model.py executed unmodified; reduced width and CPU training budget used for held-out metrics.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("author_archive", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.write_text(json.dumps(run(a.author_archive, a.csv), indent=2) + "\n", encoding="utf-8")
