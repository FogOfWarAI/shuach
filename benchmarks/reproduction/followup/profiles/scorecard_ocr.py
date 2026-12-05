"""Measure OCR field errors on controlled scorecards rendered from real esports match totals."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont


def recognize(images, session, tokens):
    batch = []
    for image in images:
        width = min(320, round(48 * image.width / image.height))
        scaled = image.convert("RGB").resize((width, 48), Image.Resampling.BILINEAR)
        tensor = np.zeros((3, 48, 320), dtype=np.float32)
        tensor[:, :, :width] = np.asarray(scaled, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1
        batch.append(tensor)
    out = []
    for i in range(0, len(batch), 8):
        scores = session.run(None, {session.get_inputs()[0].name: np.stack(batch[i : i + 8])})[0]
        for row in scores.argmax(axis=2):
            keep = np.r_[True, row[1:] != row[:-1]] & (row != 0)
            out.append("".join(tokens[k] for k in row[keep]))
    return out


def evaluate(path, weights):
    data = pd.read_csv(path, usecols=["match_id", "kills", "deaths", "assists"])
    data = (
        data.dropna()
        .drop_duplicates("match_id")
        .sort_values("match_id")
        .sample(n=100, random_state=11)
    )
    truth = data[["kills", "deaths", "assists"]].astype(int).to_numpy()
    fontfile = Path(get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"
    font = ImageFont.truetype(str(fontfile), 22)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(weights), sess_options=options, providers=["CPUExecutionProvider"]
    )
    tokens = [""] + session.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    runs = {}
    for scale in [1, 0.5, 0.3]:
        lines, cells = [], []
        for numbers in truth:
            image = Image.new("L", (180, 38), 28)
            draw = ImageDraw.Draw(image)
            for j, value in enumerate(numbers):
                draw.text((j * 60 + 5, 5), str(value), fill=235, font=font)
            # Simulate a low-resolution scoreboard before applying either recognition protocol.
            observed = image.resize(
                (round(180 * scale), round(38 * scale)), Image.Resampling.BILINEAR
            )
            lines.append(observed)
            cells.extend(
                observed.crop(
                    (round(j * 60 * scale), 0, round((j + 1) * 60 * scale), observed.height)
                )
                for j in range(3)
            )
        line_fields = [re.findall(r"[0-9]+", s) for s in recognize(lines, session, tokens)]
        crop_fields = np.asarray(recognize(cells, session, tokens)).reshape((-1, 3))
        results = {}
        for name, pred in [("full_line", line_fields), ("known_column_crops", crop_fields)]:
            correct = [
                [j < len(row) and row[j].strip() == str(value) for j, value in enumerate(numbers)]
                for row, numbers in zip(pred, truth)
            ]
            results[name] = {
                "field_exact": float(np.mean(correct)),
                "three_fields_exact": float(
                    np.mean([len(row) == 3 and all(fields) for row, fields in zip(pred, correct)])
                ),
                "extra_fields_rows": int(sum(len(row) > 3 for row in pred)),
            }
        runs[str(scale)] = results
    return {
        "data_source": "https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches",
        "ocr_release": "rapidocr_onnxruntime==1.4.4/ch_PP-OCRv4_rec_infer.onnx",
        "onnxruntime": ort.__version__,
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "font_sha256": hashlib.sha256(fontfile.read_bytes()).hexdigest(),
        "scorecards_per_scale": len(truth),
        "fields_per_scale": truth.size,
        "results_by_scale": runs,
        "scope": "Real archived kills, deaths and assists rendered into synthetic, fixed-layout scorecards. The upstream PP-OCRv4 recognizer uses CTC greedy decoding. Bounding boxes come from the renderer. This only stress-tests numeric transcription; real BGMI screenshots, layout detection and independent ratings of coaching advice are unavailable.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("players_zip", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.players_zip, a.weights), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
