"""Run every Table III GCN-WP combination, selecting on the Korean league."""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

REV = "df9e4bde9b0d9f42f85bc8c4c8e0af024c64c0c5"
OCT16 = "dd5d01b8fc84ca4e9c788eab942f73bf9a580be542a2ef6041dbf03733e80a7c"


def export(repo, folder):
    out = folder / "gcn"
    out.mkdir()
    for name in ("__init__", "utils", "models", "layers", "metrics", "inits"):
        code = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{REV}:gcn/{name}.py"]
        ).decode()
        code = code.replace("import tensorflow as tf", "import tensorflow.compat.v1 as tf")
        code = code.replace(
            "from scipy.sparse.linalg.eigen.arpack import eigsh",
            "from scipy.sparse.linalg import eigsh",
        )
        code = code.replace("dtype=np.bool)", "dtype=bool)")
        if name == "models":
            # The release contains its second GCN layer three times in comments.
            # Activate exactly the first copy for the paper's two-layer arm.
            start = code.index("        # self.layers.append(GraphConvolution")
            end = code.index("logging=self.logging))", start) + len("logging=self.logging))")
            layer = "\n".join(
                "            " + line.strip()[2:] for line in code[start:end].splitlines()
            )
            code = code[:start] + "        if FLAGS.hidden2:\n" + layer + code[end:]
            code = code.replace(
                "GraphConvolution(input_dim=FLAGS.hidden2,",
                "GraphConvolution(input_dim=FLAGS.hidden2 or FLAGS.hidden1,",
            )
        (out / (name + ".py")).write_text(code, encoding="utf8")


def sweep(job):
    repo, data, view, method, cache = job
    import numpy as np
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    with TemporaryDirectory() as tmp:
        export(repo, Path(tmp))
        sys.path.insert(0, tmp)
        from gcn import utils
        from gcn.layers import _LAYER_UIDS
        from gcn.models import GCN

        flags = tf.app.flags
        if "hidden1" not in flags.FLAGS:
            flags.DEFINE_integer("hidden1", 32, "First hidden width")
            flags.DEFINE_integer("hidden2", 0, "Second hidden width (0 uses one layer)")
            flags.DEFINE_float("learning_rate", 0.01, "Released learning rate")
            flags.DEFINE_float("weight_decay", 5e-4, "Released regularization")
        # Do not parse the experiment driver's CLI flags as TensorFlow flags.
        flags.FLAGS(["gcn_sweep"])
        np.random.seed(123)
        adj, x, yt, yv, yh, mt, mv, mh, _ = utils.load_data_lol(
            [str(data)], view, (["LPL"], ["LCK"], ["LCS"])
        )
        features = utils.preprocess_features(x)
        supports = (
            [utils.preprocess_adj(adj)] if method == "gcn" else utils.chebyshev_polynomials(adj, 3)
        )
        grid = list(itertools.product((32, 64, 128), (0, 32, 64, 128), (0.1, 0.25, 0.5)))
        records = []
        for width, extra, dropout in grid:
            file = cache / f"{view}-{method}-{width}-{extra}-{dropout}.json"
            if file.is_file():
                records.append(json.loads(file.read_text()))
                continue
            flags.FLAGS.hidden1, flags.FLAGS.hidden2 = width, extra
            tf.reset_default_graph()
            tf.set_random_seed(123)
            _LAYER_UIDS.clear()
            ph = {
                "support": [tf.sparse_placeholder(tf.float32) for _ in supports],
                "features": tf.sparse_placeholder(
                    tf.float32, shape=tf.constant(features[2], dtype=tf.int64)
                ),
                "labels": tf.placeholder(tf.float32, (None, yt.shape[1])),
                "labels_mask": tf.placeholder(tf.int32),
                "dropout": tf.placeholder_with_default(0.0, ()),
                "num_features_nonzero": tf.placeholder(tf.int32),
            }
            network = GCN(ph, input_dim=features[2][1], logging=False)
            train = utils.construct_feed_dict(features, supports, yt, mt, ph)
            train[ph["dropout"]] = dropout
            val = utils.construct_feed_dict(features, supports, yv, mv, ph)
            test = utils.construct_feed_dict(features, supports, yh, mh, ph)
            history = []
            with tf.Session() as sess:
                sess.run(tf.global_variables_initializer())
                for epoch in range(1000):
                    sess.run(network.opt_op, feed_dict=train)
                    cost, accuracy = sess.run([network.loss, network.accuracy], feed_dict=val)
                    history.append(float(cost))
                    if epoch > 50 and cost > np.mean(history[-51:-1]):
                        break
                test_loss, test_accuracy = sess.run(
                    [network.loss, network.accuracy], feed_dict=test
                )
            row = {
                "view": view,
                "method": method,
                "width": width,
                "width2": extra,
                "dropout": dropout,
                "epochs": epoch + 1,
                "validation_loss": float(cost),
                "validation_accuracy": float(accuracy),
                "test_loss": float(test_loss),
                "test_accuracy": float(test_accuracy),
            }
            file.write_text(json.dumps(row, allow_nan=False))
            records.append(row)
    return records


def main(args):
    if hashlib.sha256(args.data.read_bytes()).hexdigest() != OCT16:
        raise ValueError("expected October 16 release")
    args.cache.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.repo.resolve(), args.data.resolve(), view, method, args.cache.resolve())
        for view, method in itertools.product(("default", "delta"), ("gcn", "gcn_cheby"))
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for group in pool.map(sweep, jobs) for row in group]
    ranked = sorted(rows, key=lambda r: (-r["validation_accuracy"], r["validation_loss"]))
    return {
        "record": 105,
        "source_revision": REV,
        "data_sha256": OCT16,
        "table": "III",
        "seed": 123,
        "train_validation_test": ["LPL", "LCK", "LCS"],
        "configurations": len(rows),
        "choice": "Maximum validation accuracy with final validation loss as tie-break; LCS withheld for selection.",
        "best": ranked[0],
        "cells": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("repo", "data", "cache", "output"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        TF_NUM_INTRAOP_THREADS="1",
        TF_NUM_INTEROP_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TF_ENABLE_ONEDNN_OPTS="0",
    )
    args.output.write_text(
        json.dumps(main(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
