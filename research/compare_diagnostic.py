"""Compare a targeted diagnostic run with the same scenarios from a full baseline."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from summarize import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("diagnostic", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    baseline = json.loads((args.baseline / "summary.json").read_text())
    base_protocol = json.loads((args.baseline / "protocol.json").read_text())
    protocol = json.loads((args.diagnostic / "protocol.json").read_text())
    assert baseline["complete"], "Baseline must have complete coverage"
    for key in ("benchmark", "seed", "allocator", "weights", "configuration_files", "external_sources"):
        assert base_protocol[key] == protocol[key], key
    base_rows = {row["token"]: row for row in base_protocol["rows"]}
    assert all(row == base_rows[row["token"]] for row in protocol["rows"])

    diagnostic = summarize(args.diagnostic)
    assert diagnostic["complete"] or args.allow_partial, diagnostic["coverage"]
    by_token = {row["token"]: row for row in baseline["per_scenario"]}
    groups = defaultdict(list)
    rows = []
    for condition in diagnostic["per_scenario"]:
        token = condition["token"]
        original = by_token[token]
        score, reference = condition["score"], original["score"]
        row = dict(token=token, scenario_type=condition["scenario_type"],
                   score=score, baseline=reference, delta=score-reference,
                   metric_deltas={key: value-original[key]
                                  for key, value in condition.items()
                                  if key != "score" and isinstance(value, (int, float)) and key in original})
        rows.append(row)
        groups["all"].append(row)
        groups["baseline_zero" if reference == 0 else "baseline_positive"].append(row)
        groups[condition["scenario_type"]].append(row)

    summary = {}
    for name, group in groups.items():
        summary[name] = dict(count=len(group),
                             baseline=mean(row["baseline"] for row in group),
                             score=mean(row["score"] for row in group),
                             mean_delta=mean(row["delta"] for row in group),
                             improved=sum(row["delta"] > 1e-8 for row in group),
                             regressed=sum(row["delta"] < -1e-8 for row in group),
                             zero_scores=sum(row["score"] == 0 for row in group))
    report = dict(scope="Target-informed matched diagnostic subset",
                  baseline=str(args.baseline.resolve()), diagnostic=str(args.diagnostic.resolve()),
                  coverage=diagnostic["coverage"], complete=diagnostic["complete"],
                  groups=summary, cases=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(complete=report["complete"], **summary.get("all", {}))))


if __name__ == "__main__":
    main()
