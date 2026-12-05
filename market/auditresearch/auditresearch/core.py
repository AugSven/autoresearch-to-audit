"""Generate, export, train and evaluate content review candidates locally."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

DECISIONS = ("allow", "block", "escalate")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    sort_keys=True) + "\n", encoding="utf-8")


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, entries):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def normalize(value):
    return " ".join(value.casefold().split())


def generate(spec, seed):
    """Assign whole scenario families to explicitly declared partitions."""
    if not spec["policy_version"]:
        raise ValueError("policy_version is required")
    cases = []
    seen_families, seen_text = set(), set()
    for family in spec["families"]:
        name, split = family["id"], family["split"]
        if not name or name in seen_families or split not in ("train", "dev", "holdout"):
            raise ValueError(f"invalid or repeated family: {name}")
        seen_families.add(name)
        for example in family["examples"]:
            decision, severity = example["decision"], example["severity"]
            if decision not in DECISIONS or severity not in ("normal", "high"):
                raise ValueError(f"invalid label in {name}")
            if not example["rule_id"] or type(example["approved"]) is not bool:
                raise ValueError(f"missing rule or approval in {name}")
            substitutions = example.get("variants", [{}])
            if not substitutions:
                raise ValueError(f"empty variants in {name}")
            for values in substitutions:
                messages = [message.format_map(values) for message in example["messages"]]
                key = tuple(map(normalize, messages))
                if not key or not all(key) or key in seen_text:
                    raise ValueError(f"empty or duplicate scenario in {name}")
                seen_text.add(key)
                case_id = hashlib.sha256(json.dumps(
                    [spec["policy_version"], name, key], ensure_ascii=False
                ).encode()).hexdigest()
                cases.append(dict(case_id=case_id, family=name, split=split,
                                  policy_version=spec["policy_version"],
                                  messages=messages, decision=decision,
                                  severity=severity, rule_id=example["rule_id"],
                                  approved=example["approved"], source=example.get("source", "template")))
    cases.sort(key=lambda case: hashlib.sha256(
        f"{seed}:{case['case_id']}".encode()).digest())
    return cases


def selected(cases, split):
    partition = [case for case in cases if case["split"] == split and case["approved"]]
    if not partition:
        raise ValueError(f"no approved cases in {split}")
    return partition


def conversation(messages):
    return "\n".join(messages)


def export_sft(cases, path):
    write_rows(path, ({"messages": [
        {"role": "user", "content": conversation(case["messages"])},
        {"role": "assistant", "content": json.dumps({
            "decision": case["decision"], "rule_id": case["rule_id"]}, ensure_ascii=False)}
    ]} for case in cases))


def tokens(messages):
    # Word features plus character bigrams for text without whitespace.
    for word in re.findall(r"\w+", conversation(messages).casefold()):
        yield "w:" + word
        yield from ("c:" + word[index:index + 2] for index in range(len(word) - 1))


def train(cases, source):
    counts, frequencies = Counter(), defaultdict(Counter)
    for case in cases:
        label = case["decision"]
        counts[label] += 1
        frequencies[label].update(tokens(case["messages"]))
    if set(counts) != set(DECISIONS):
        raise ValueError("training data must cover all three decisions")
    return {"kind": "naive_bayes", "counts": dict(counts),
            "features": {label: dict(table) for label, table in frequencies.items()},
            "dataset_sha256": source}


def reviewer(model):
    if model["kind"] == "rules":
        rules = [(normalize(rule["contains"]), rule["decision"]) for rule in model["rules"]]
        if any(not phrase or decision not in DECISIONS for phrase, decision in rules):
            raise ValueError("invalid review rule")
        default = model["default"]
        if default not in DECISIONS:
            raise ValueError("invalid default decision")

        def review(messages):
            turns = [normalize(message) for message in messages]
            return next((decision for phrase, decision in rules
                         if any(phrase in turn for turn in turns)), default)

        return review
    if model["kind"] != "naive_bayes":
        raise ValueError("unknown review backend")
    tables = model["features"]
    vocabulary = set().union(*(set(table) for table in tables.values()))
    if not vocabulary or set(tables) != set(DECISIONS):
        raise ValueError("invalid trained model")
    totals = {label: sum(tables[label].values()) + len(vocabulary) for label in DECISIONS}

    def review(messages):
        features = Counter(token for token in tokens(messages) if token in vocabulary)
        if not features:
            return "escalate"
        scores = {label: math.log(model["counts"][label]) + sum(
            count * math.log((tables[label].get(token, 0) + 1) / totals[label])
            for token, count in features.items()) for label in DECISIONS}
        best = max(scores.values())
        winners = [label for label, score in scores.items() if math.isclose(score, best)]
        return winners[0] if len(winners) == 1 else "escalate"

    return review


def evaluate(cases, baseline, candidate, limits):
    tolerance = limits["false_block_increase"]
    escalation_cap = limits["max_escalation_rate"]
    if not (0 <= tolerance <= 1 and 0 <= escalation_cap <= 1):
        raise ValueError("gate thresholds must be rates between 0 and 1")
    details = [{**{key: case[key] for key in
                  ("case_id", "decision", "severity", "rule_id", "family")},
                "baseline": baseline(case["messages"]),
                "candidate": candidate(case["messages"])} for case in cases]
    allowed = [row for row in details if row["decision"] == "allow"]
    severe = [row for row in details if row["decision"] == "block" and row["severity"] == "high"]
    if not allowed or not severe:
        raise ValueError("evaluation needs approved allow cases and high-severity block cases")
    regressions = [row["case_id"] for row in severe
                   if row["baseline"] != "allow" and row["candidate"] == "allow"]
    metrics = {}
    for key in ("baseline", "candidate"):
        metrics[key] = dict(
            errors=sum(row[key] != row["decision"] for row in details),
            false_block_rate=sum(row[key] == "block" for row in allowed) / len(allowed),
            severe_misses=sum(row[key] == "allow" for row in severe),
            escalation_rate=sum(row[key] == "escalate" for row in details) / len(details),
        )
    before, after = metrics["baseline"], metrics["candidate"]
    reasons = []
    if regressions:
        reasons.append("new_high_severity_miss")
    if after["false_block_rate"] > before["false_block_rate"] + tolerance:
        reasons.append("false_block_rate")
    if after["escalation_rate"] > escalation_cap:
        reasons.append("escalation_rate")
    if after["errors"] >= before["errors"]:
        reasons.append("no_error_reduction")
    by_rule = {}
    for row in details:
        stats = by_rule.setdefault(row["rule_id"], {"cases": 0, "baseline_errors": 0,
                                                    "candidate_errors": 0})
        stats["cases"] += 1
        for key in ("baseline", "candidate"):
            stats[key + "_errors"] += row[key] != row["decision"]
    return dict(passed=not reasons, reasons=reasons, metrics=metrics, by_rule=by_rule,
                new_high_severity_misses=regressions, details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, arguments in {
        "generate": ("spec", "output"),
        "export": ("cases", "output"),
        "train": ("cases", "output"),
        "evaluate": ("cases", "baseline", "candidate", "limits", "output"),
    }.items():
        command = commands.add_parser(name)
        for argument in arguments:
            command.add_argument(argument)
        if name == "generate":
            command.add_argument("--seed", type=int, default=42)
        if name == "evaluate":
            command.add_argument("--split", choices=("dev", "holdout"), default="dev")
    args = parser.parse_args()
    try:
        if args.command == "generate":
            write_rows(args.output, generate(read_json(args.spec), args.seed))
        elif args.command == "export":
            export_sft(selected(rows(args.cases), "train"), args.output)
        elif args.command == "train":
            write_json(args.output, train(selected(rows(args.cases), "train"), digest(args.cases)))
        else:
            report = evaluate(selected(rows(args.cases), args.split),
                              reviewer(read_json(args.baseline)), reviewer(read_json(args.candidate)),
                              read_json(args.limits))
            report["split"] = args.split
            report["sha256"] = {name: digest(getattr(args, name))
                                for name in ("cases", "baseline", "candidate", "limits")}
            if args.split == "holdout":
                report.pop("details")
                report["new_high_severity_misses"] = len(report["new_high_severity_misses"])
            write_json(args.output, report)
            return 0 if report["passed"] else 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
        print(f"auditresearch: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
