"""Execute the released Case_Study.R and record its original train/test estimates."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def run(release, rscript, work_dir):
    original = (release / "Case_Study.R").read_bytes()
    with TemporaryDirectory(dir=work_dir) as folder:
        work = Path(folder)
        (work / "data").mkdir()
        for source in release.glob("matchtable_part*.Rda"):
            try:
                os.link(source, work / source.name)
            except OSError:
                shutil.copyfile(source, work / source.name)
        # Current compatible RSQLite releases expose STDEV via initExtension().
        code = original.decode("utf8")
        anchor = 'mydb <- dbConnect(RSQLite::SQLite(), "my-db.sqlite")'
        if code.count(anchor) != 1:
            raise ValueError("unexpected Case_Study.R revision")
        code = code.replace(anchor, anchor + "\nRSQLite::initExtension(mydb)")
        code += """
write.csv(data.frame(model=c("null", paste0("streak",1:5), paste0("winrate",2:4)),
  negative_loglikelihood=-c(outofsampleLLH_null, outofsampleLLH_1,
    losingstreak$oosLLH, winrate$oosLLH)), "likelihoods.csv", row.names=FALSE)
writeLines(c(as.character(getRversion()), as.character(packageVersion("RSQLite")),
  as.character(nrow(traindata)), as.character(nrow(testdata))), "versions.txt")
"""
        script = work / "run.R"
        script.write_text(code, encoding="utf8")
        subprocess.run([str(rscript), "--vanilla", str(script)], cwd=work, check=True)
        versions = (work / "versions.txt").read_text().splitlines()
        with (work / "likelihoods.csv").open(newline="") as stream:
            ll = {
                row["model"]: float(row["negative_loglikelihood"]) for row in csv.DictReader(stream)
            }
        state_matches = {}
        for path in sorted(work.glob("initialstate_*.csv")):
            with path.open(newline="") as actual, (release / path.name).open(newline="") as stored:
                state_matches[path.name] = list(csv.reader(actual)) == list(csv.reader(stored))
    if len(ll) != 9 or len(state_matches) != 4:
        raise ValueError("author script did not emit the expected models and initial states")
    return {
        "upstream_script_sha256": hashlib.sha256(original).hexdigest(),
        "R": versions[0],
        "RSQLite": versions[1],
        "train_rows": int(versions[2]),
        "test_rows": int(versions[3]),
        "seed": 12345678,
        "out_of_sample_negative_log_likelihood": ll,
        "matches_released_initial_states": state_matches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.release, args.rscript, args.work_dir), indent=2) + "\n"
    )
