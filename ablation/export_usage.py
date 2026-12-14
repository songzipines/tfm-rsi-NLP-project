"""Optional maintainer step. Export numeric billing metadata from the original local transcripts.

The public replay consumes the CSV, so neither transcripts nor an API key are needed.
"""
import csv
from run import ROOT, read, check


def extract():
    jobs = read(ROOT / "ablation/candidates.json")["jobs"]
    with (ROOT / "analysis/latest_21_seed_scores.csv").open(encoding="utf-8-sig") as f:
        reused = {f"tabarena-{r['task']}-s{r['seed']}" for r in csv.DictReader(f)
                  if r["arm"] == "rsi" and r["phase"] == "Thinking8"}
    for stage, keys, folder, suffix in [
        ("A", jobs, "rsi-plus2-gpu", ".json"),
        ("Thinking8", reused, "rsi-se025-thinking-r78-gpu", "-rsi.json"),
    ]:
        for stem in sorted(keys):
            raw = read(ROOT / "results" / folder / (stem + suffix))
            check(raw["complete"] and len(raw["transcript"]) == 2, stem)
            if stage == "A":
                job = jobs[stem]
                check(raw["winner"] == job["winner"] and raw["start"] == job["start"], stem)
                for k, rec in job["records"].items():
                    check(all(raw["records"][k][a] == rec[a] for a in ("ops", "losses")), stem)
            for i, key in enumerate(sorted(raw["transcript"]), 1):
                resp = raw["transcript"][key]["response"]
                check(resp["finish_reason"] == "stop", stem)
                yield dict(stage=stage, job=stem, step=i, model=resp["model"],
                           effort=raw["identity"]["effort"], gpu=raw["identity"]["model"]["device_name"],
                           **{k: resp["usage"][k] for k in
                              ("prompt_tokens", "completion_tokens", "total_tokens")})


if __name__ == "__main__":
    rows = list(extract())
    check(len(rows) == 156, "Expected 78 two-round histories")
    with (ROOT / "analysis/continuation_usage.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
