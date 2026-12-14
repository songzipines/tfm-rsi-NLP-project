"""Rebuild the course tables using only Python 3.9+ and committed logs. No training."""
import argparse
import csv
import io
from collections import Counter, defaultdict
from math import isfinite
from statistics import mean, stdev, variance

from run import ROOT, INPUT_SHA, REF_SHA, check, digest, freeze, read

OUT = ROOT / "analysis" / "course"
EXT = ROOT / "results" / "feedback-extension"
SEL = ROOT / "results" / "selection-ablation"
EPS = 1e-6
SIGN = {"roc_auc": 1, "log_loss": -1, "rmse": -1}
TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fin:
        return list(csv.DictReader(fin))


def export(name, rows, verify):
    if isinstance(rows, str):
        content = rows
    else:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        content = buf.getvalue()
    if verify:
        check((OUT / name).read_text(encoding="utf-8") == content, "Mismatch in " + name)
    else:
        OUT.mkdir(exist_ok=True)
        with (OUT / name).open("w", encoding="utf-8", newline="\n") as out:
            out.write(content)


def outcome(x):
    return "W" if x > EPS else "L" if x < -EPS else "T"


def beats(a, b):
    return mean(a) < mean(b) and sum(x < y for x, y in zip(a, b)) >= 2


def replay(job, anchor, entry, arm):
    """D/E share a fixed eligibility test, even when their edit parents change."""
    records = job["records"].copy()
    ident = entry["identity"]
    check(ident["job"] == digest(dict(job, anchor=anchor)) and ident["arm"] == arm, arm)
    check(len(entry["rounds"]) == 2 and ident["effort"] == "high" and ident["cap"] == 16384, arm)
    chosen = anchor
    candidates = []
    for n, step in enumerate(entry["rounds"], 1):
        parent = chosen
        check(step["parent"] == parent and len(step["rows"]) == 2 and step["finish"] == "stop", arm)
        for i, row in enumerate(step["rows"], 1):
            slot = row["slot"]
            check(slot == f"r{n}p{i}" and row["status"] in ("evaluated", "invalid", "duplicate"), slot)
            if row["status"] != "evaluated":
                continue
            losses, ops = row["losses"], row["ops"]
            check(len(losses) == 3 and all(map(isfinite, losses)), slot)
            check(all(r["ops"] != ops for r in records.values()), "Repeated candidate")
            records[slot] = dict(losses=losses, ops=ops)
            eligible = all(beats(losses, records[ref]["losses"]) for ref in (anchor, "empty"))
            if eligible and mean(losses) < mean(records[chosen]["losses"]):
                chosen = slot
            candidates.append(dict(arm=arm, slot=slot, parent=parent, eligible=eligible,
                                   parent_ops=len(records[parent]["ops"]), ops=len(ops),
                                   cv_loss=mean(losses), gain_vs_B=mean(records[anchor]["losses"])-mean(losses),
                                   gain_vs_parent=mean(records[parent]["losses"])-mean(losses)))
    return dict(start=anchor, selected=chosen, **records[chosen]), candidates


def make_plans(jobs):
    plans, logs, candidates = {}, {}, []
    for arm in "BC":
        plan = freeze(arm, jobs)
        check(plan == read(SEL / arm / "selection.json"), arm)
        plans[arm] = plan
    for arm in "DE":
        logs[arm] = read(EXT / arm / "trials.json")
        check(logs[arm].keys() == jobs.keys(), arm)
        plans[arm] = {}
        for stem, job in jobs.items():
            anchor = plans["B"]["jobs"][stem]["selected"]
            best, rows = replay(job, anchor, logs[arm][stem], arm)
            plans[arm][stem] = best
            candidates.extend(dict(job=stem, selected=r["slot"] == best["selected"], **r) for r in rows)
        check(plans[arm] == read(EXT / arm / "selection.json"), arm)
    # Finish all validation decisions before loading any test scores. On ties prefer D.
    picks = {s: min("DE", key=lambda a: mean(plans[a][s]["losses"])) for s in jobs}
    return plans, picks, logs, candidates


def evaluations(jobs, plans):
    refs = read(ROOT / "ablation/reference_A.json")
    check(digest(refs) == REF_SHA and refs.keys() == jobs.keys(), "Changed A")
    all_tests = {"A": refs}
    for arm in "BCDE":
        early = arm in "BC"
        plan = plans[arm]
        entries = plan["jobs"] if early else plan
        state = read((SEL if early else EXT) / arm / "evaluations.json")
        check(state["selection_sha256" if early else "plan_sha"] == digest(plan), arm)
        changed = {s for s, row in entries.items() if row["selected"] != row["A" if early else "start"]}
        check(state["tests"].keys() == changed, arm)
        tests = {**all_tests["A" if early else "B"], **state["tests"]}
        for s, rec in tests.items():
            row = entries[s]
            sha = row["ops_sha256"] if early else digest(row["ops"])
            check(rec["split"] == refs[s]["split"] and rec["ops_sha256"] == sha, s)
        all_tests[arm] = tests
    return all_tests


def merge(jobs, plans, picks, tests):
    by_key, info = defaultdict(dict), {}
    for row in csv_rows(ROOT / "analysis/latest_21_seed_scores.csv"):
        t, seed, arm = row["task"], int(row["seed"]), row["arm"]
        key = (t, seed)
        meta = row["dataset"], row["metric"]
        check(info.setdefault(t, meta) == meta and arm not in by_key[key], str(key))
        check(arm in ("empty", "free", "structured", "rsi") and isfinite(float(row["score"])), arm)
        by_key[key][arm] = float(row["score"])
        if arm == "rsi":
            by_key[key]["phase"] = row["phase"]
    rows = []
    for (t, seed), val in sorted(by_key.items()):
        stem = f"tabarena-{t}-s{seed}"
        check((stem not in jobs) == (val["phase"] == "Thinking8"), stem)
        check({"empty", "structured", "rsi"} <= val.keys(), stem)
        name, metric = info[t]
        data = dict(task=t, dataset=name, seed=seed, metric=metric, empty=val["empty"],
                    structured=val["structured"], prior_rsi=val["rsi"], prior_phase=val["phase"],
                    free=val.get("free", ""), **dict.fromkeys("ABCDEF", ""))
        if stem in jobs:
            job = jobs[stem]
            check(job["train"]["dataset"] == name and job["task"] == t and job["seed"] == seed, stem)
            for a, store in tests.items():
                check(store[stem]["scores"]["metric"] == metric, stem)
                data[a] = store[stem]["scores"]["value"]
            d, e = (plans[a][stem] for a in "DE")
            pick = picks[stem]
            winner = plans[pick][stem]
            source = "B" if winner["selected"] == winner["start"] else pick
            data.update(F=data[pick], system=data[pick], source=source, start=job["start"],
                        A_slot=job["winner"], B_slot=d["start"], C_slot=plans["C"]["jobs"][stem]["selected"],
                        D_slot=d["selected"], E_slot=e["selected"], same_DE_ops=d["ops"] == e["ops"])
        else:
            data.update(system=val["rsi"], source="Thinking8", start="", A_slot="", B_slot="",
                        C_slot="", D_slot="", E_slot="", same_DE_ops="")
        rows.append(data)
    check(len(rows) == 78 and len(info) == 21 and sum(r["F"] != "" for r in rows) == 54, "Coverage")
    check(sum(r["free"] != "" for r in rows) == 18, "Free coverage")
    return rows


def by_task(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"]].append(r)
    return groups


def spread(values):
    # Stable text across Python versions with different last-bit rounding of stdev.
    # Keep raw scores and all selection/tie decisions at full precision.
    return dict(n=len(values), mean=format(mean(values), ".12g"),
                sd=format(stdev(values), ".12g"), variance=format(variance(values), ".12g"))


def compare(rows):
    main = [r for r in rows if r["F"] != ""]
    methods = ["empty", "structured", "free", "prior_rsi", *"ABCDEF", "system"]
    summary, pairs, counts = [], [], []
    for task, group in by_task(rows).items():
        for a in methods:
            values = [r[a] for r in group if r[a] != ""]
            if values:
                summary.append(dict(task=task, dataset=group[0]["dataset"], metric=group[0]["metric"],
                                    method=a, **spread(values)))
    contrasts = [("B", "A"), ("C", "A"), ("B", "C"), ("D", "B"), ("E", "B"), ("E", "D"), ("F", "B")]
    contrasts += [(a, b) for a in "ABCDEF" for b in ("empty", "structured")]
    for a, b in contrasts + [("system", "empty"), ("system", "structured")]:
        scope = rows if a == "system" else main
        task_counts, seed_counts = Counter(), Counter()
        for task, group in by_task(scope).items():
            metric = group[0]["metric"]
            gains = [SIGN[metric] * (r[a] - r[b]) for r in group]
            decision = outcome(mean(gains))
            task_counts[decision] += 1
            per_seed = Counter(map(outcome, gains))
            seed_counts.update(per_seed)
            pairs.append(dict(task=task, dataset=group[0]["dataset"], metric=metric, method=a,
                              reference=b, **spread(gains), result=decision,
                              **{k: per_seed[k] for k in "WTL"}))
        counts.append(dict(method=a, reference=b, tasks=sum(task_counts.values()),
                           **{f"task_{k}": task_counts[k] for k in "WTL"},
                           pairs=len(scope), **{f"pair_{k}": seed_counts[k] for k in "WTL"}))
    return summary, pairs, counts


def audit(rows, candidates):
    main = {f"tabarena-{x['task']}-s{x['seed']}": x for x in rows if x["F"] != ""}
    results = []

    def record(group, event, count, total):
        results.append(dict(group=group, event=event, count=count, denominator=total))

    unchanged = [r for r in main.values() if r["A_slot"] == r["start"]]
    record("A", "no_update", len(unchanged), len(main))
    for arm in "BC":
        record("A_no_update", "updated_by_" + arm,
               sum(r[arm+"_slot"] != r["start"] for r in unchanged), len(unchanged))
    for arm in "BDE":
        record("F", "from_" + arm, sum(r["source"] == arm for r in main.values()), len(main))
    for arm, group in (("F", list(main.values())), ("system", rows)):
        def wins_both(g):
            return all(outcome(mean(SIGN[r["metric"]] * (r[arm]-r[b]) for r in g)) == "W"
                       for b in ("empty", "structured"))
        tasks = by_task(group)
        record(arm, "beats_both", sum(wins_both(g) for g in tasks.values()), len(tasks))
    deletions = [main[c["job"]] for c in candidates if c["selected"] and c["arm"] == "E"
                 and c["slot"].endswith("p1") and c["ops"] == c["parent_ops"] - 1]
    record("E", "selected_single_deletion", len(deletions), sum(r["E_slot"] != r["B_slot"] for r in main.values()))
    record("E_deletion", "beats_B", sum(outcome(SIGN[r["metric"]]*(r["E"]-r["B"])) == "W"
                                        for r in deletions), len(deletions))
    shared = [r for r in main.values() if r["same_DE_ops"] and r["D"] != r["E"]]
    record("DE", "same_ops_different_score", len(shared), len(main))
    # Reuse a single measured score when the two branches chose identical operations.
    for keep in "DE":
        copy = [dict(r) for r in main.values()]
        for r in copy:
            if r["same_DE_ops"]:
                r["D"] = r["E"] = r["F"] = r[keep]
        for row in compare(copy)[2]:
            a, b = row["method"], row["reference"]
            if (a, b) in (("E", "D"), ("F", "B"), ("F", "empty"), ("F", "structured")):
                for k in "WTL":
                    record("shared_score_" + keep, f"{a}_vs_{b}_{k}", row["task_"+k], row["tasks"])
    return results

def resources(logs, jobs):
    data = defaultdict(list)
    for r in csv_rows(ROOT / "analysis/continuation_usage.csv"):
        data[r["stage"]].append(r)
    result = []
    for arm in "DE":
        for stem, entry in logs[arm].items():
            for step, x in enumerate(entry["rounds"], 1):
                data[arm].append(dict(job=stem, step=step, model=entry["identity"]["model"],
                                      effort=entry["identity"]["effort"], gpu=entry["runtime"]["device_name"],
                                      **x["usage"]))
    for arm in ("Thinking8", "A", "D", "E"):
        calls = data[arm]
        keys = {(r["job"], int(r["step"])) for r in calls}
        names = {r["job"] for r in calls}
        if arm == "Thinking8":
            check(len(names) == 24 and not names.intersection(jobs), arm)
        else:
            check(names == jobs.keys(), arm)
        check(len(keys) == len(calls) == len(names)*2 and {i for _, i in keys} == {1, 2}, arm)
        check(all(int(x[TOKENS[0]]) + int(x[TOKENS[1]]) == int(x[TOKENS[2]]) for x in calls), arm)
        statuses = Counter()
        if arm in logs:
            statuses.update(row["status"] for entry in logs[arm].values()
                            for step in entry["rounds"] for row in step["rows"])
        result.append(dict(stage=arm, pairs=len(names), calls=len(calls),
                           **{k: sum(int(x[k]) for x in calls) for k in TOKENS},
                           **{k: ", ".join(sorted({r[k] for r in calls})) for k in ("model","effort","gpu")},
                           evaluated=statuses["evaluated"] if statuses else "",
                           invalid=statuses["invalid"] if statuses else ""))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with committed outputs without writing")
    args = parser.parse_args()
    history = read(ROOT / "ablation/candidates.json")
    check(digest(history) == INPUT_SHA, "Changed candidate history")
    jobs = history["jobs"]
    plans, picks, logs, candidates = make_plans(jobs)
    rows = merge(jobs, plans, picks, evaluations(jobs, plans))
    summary, pairs, counts = compare(rows)
    usage = resources(logs, jobs)
    for name, values in [("seeds", rows), ("scores", summary), ("paired_gains", pairs),
                         ("comparisons", counts), ("resources", usage), ("candidates", candidates),
                         ("audit", audit(rows, candidates))]:
        export(name + ".csv", values, args.check)
    for r in counts:
        if (r["method"], r["reference"]) in [("D","B"), ("E","B"), ("E","D"), ("F","B"),
                                             ("F","structured"), ("system","empty")]:
            print(r["method"], "vs", r["reference"], "tasks W/T/L", *(r["task_"+k] for k in "WTL"))
    print("Verified committed tables" if args.check else "Wrote tables to analysis/course")


if __name__ == "__main__":
    main()
