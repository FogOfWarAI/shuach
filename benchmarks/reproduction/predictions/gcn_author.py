"""Run Bisberg's GCN-WP reference program on a dated Oracle's Elixir 2020 snapshot."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

AUTHOR_REV = "df9e4bde9b0d9f42f85bc8c4c8e0af024c64c0c5"
DATA_SHA = "dd5d01b8fc84ca4e9c788eab942f73bf9a580be542a2ef6041dbf03733e80a7c"


def run(repo, data):
    repo, data = repo.resolve(), data.resolve()
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if head != AUTHOR_REV or hashlib.sha256(data.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("expected pinned reference code and October 16 Oracle's Elixir data")
    runs = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "gcn"
        # Export committed author code even when a local checkout has other edits.
        package.mkdir()
        for name in ("__init__", "utils", "train_lol", "inits", "layers", "models", "metrics"):
            original = subprocess.check_output(
                ["git", "-C", str(repo), "show", f"{AUTHOR_REV}:gcn/{name}.py"]
            ).decode()
            code = original.replace(
                "import tensorflow as tf",
                "import tensorflow.compat.v1 as tf\ntf.disable_v2_behavior()",
            )
            code = code.replace(
                "from scipy.sparse.linalg.eigen.arpack import eigsh",
                "from scipy.sparse.linalg import eigsh",
            )
            code = code.replace("dtype=np.bool)", "dtype=bool)")
            if name == "train_lol":
                start = code.index("if platform == 'darwin':")
                end = code.index("data_division =", start)
                code = code[:start] + f"data_paths = [{str(data)!r}]\n" + code[end:]
                code = code.replace(
                    'print("Optimization Finished!")', 'print("EPOCHS_RUN", epoch + 1)'
                )
                pos = code.index("# Some preprocessing")
                code = (
                    code[:pos]
                    + 'print("MASK_COUNTS", *(int(x.sum()) for x in (train_mask,val_mask,test_mask)))\n'
                    + code[pos:]
                )
            (package / f"{name}.py").write_text(code, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        env.update(
            TF_NUM_INTRAOP_THREADS="2",
            TF_NUM_INTEROP_THREADS="1",
            TF_ENABLE_ONEDNN_OPTS="0",
            CUDA_VISIBLE_DEVICES="-1",
        )
        for model, view in [("gcn", "delta"), ("gcn_cheby", "delta"), ("gcn_cheby", "default")]:
            proc = subprocess.run(
                [sys.executable, "-m", "gcn.train_lol", f"--model={model}", f"--dataset={view}"],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-4000:])
            matches = re.search(r"cost=\s*([\d.]+)\s+accuracy=\s*([\d.]+)", proc.stdout)
            mask = re.search(r"MASK_COUNTS (\d+) (\d+) (\d+)", proc.stdout)
            runs[model + "_" + view] = {
                "epochs": int(re.search(r"EPOCHS_RUN (\d+)", proc.stdout)[1]),
                "loss": float(matches[1]),
                "accuracy": float(matches[2]),
                "labeled_nodes_train_validation_test": [int(g) for g in mask.groups()],
            }
    return {
        "paper_record": 105,
        "author_revision": AUTHOR_REV,
        "data_sha256": DATA_SHA,
        "data_source": "https://github.com/ktsb3/league-of-legends-data-analysis-and-prediction-model/tree/0472260782170f3ea0fd9566224f7d4f6665d313",
        "method": "Author train_lol.py unchanged learning and graph logic; TensorFlow v1 compatibility, SciPy import and numpy dtype updates",
        "environment": "TensorFlow 2.12 compat.v1, numpy 1.26.4, pandas 1.5.3, scipy 1.13.1",
        "difference": "October 16 archive in place of author's October 5 filename; train_lol.py defaults hidden=16, dropout=0.5, seed=123; article Table IV selected from wider grid. The author loader imputes and scales across whole league graphs. These are transductive node labels, not prospective match forecasts.",
        "paper_table_iv": {
            "gcn_delta": 0.551,
            "gcn_cheby_delta": 0.619,
            "gcn_cheby_default": 0.541,
        },
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.checkout, args.csv), indent=2) + "\n", encoding="utf-8"
    )
