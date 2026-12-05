"""Release operations for the local CLI."""
import argparse

from .service import Workspace, fingerprint
from . import core


def promote(workspace, dev_run, holdout_run):
    dev, holdout = (core.read_json(workspace.path("runs", run)) for run in (dev_run, holdout_run))
    keys = ("library_id", "baseline_id", "candidate_id", "model_sha256", "policy_sha256",
            "dataset_sha256", "limits_sha256", "git_sha", "seed")
    if (dev["split"] != "dev" or holdout["split"] != "holdout"
            or not dev["passed"] or not holdout["passed"]
            or any(dev[key] != holdout[key] for key in keys)):
        raise ValueError("matching successful development and holdout runs are required")
    candidate = dev["candidate_id"]
    if fingerprint(workspace.model(candidate)) != dev["model_sha256"][1]:
        raise ValueError("reviewer has changed since evaluation")
    path = workspace.root / "release.json"
    current = core.read_json(path) if path.exists() else {}
    update = {"active": candidate, "previous": current.get("active", dev["baseline_id"]),
              "dev_run": dev_run, "holdout_run": holdout_run}
    temporary = path.with_suffix(".tmp")
    core.write_json(temporary, update)
    temporary.replace(path)
    return update


def rollback(workspace):
    path = workspace.root / "release.json"
    state = core.read_json(path)
    if not state.get("previous"):
        raise ValueError("no previous release")
    state["active"], state["previous"] = state["previous"], state["active"]
    temporary = path.with_suffix(".tmp")
    core.write_json(temporary, state)
    temporary.replace(path)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="operation", required=True)
    holdout = subcommands.add_parser("holdout")
    holdout.add_argument("dev_run")
    holdout.add_argument("limits")
    publish = subcommands.add_parser("promote")
    publish.add_argument("dev_run")
    publish.add_argument("holdout_run")
    subcommands.add_parser("rollback")
    args = parser.parse_args()
    workspace = Workspace()
    if args.operation == "holdout":
        dev = core.read_json(workspace.path("runs", args.dev_run))
        if dev["split"] != "dev" or not dev["passed"]:
            parser.error("a successful development run is required")
        from .service import fingerprint
        library = workspace.path("libraries", dev["library_id"])
        limits = workspace.configured("limits", args.limits, {"demo": "limits.json"})
        limits.setdefault("false_block_increase", 0)
        if (core.digest(library.with_name("cases.jsonl")) != dev["dataset_sha256"]
                or fingerprint(limits) != dev["limits_sha256"]
                or [fingerprint(workspace.model(dev[key])) for key in ("baseline_id", "candidate_id")]
                != dev["model_sha256"]):
            parser.error("development evaluation inputs have changed")
        result = workspace.evaluate(dev["library_id"], dev["baseline_id"], dev["candidate_id"],
                                    args.limits, split="holdout")
    elif args.operation == "promote":
        result = promote(workspace, args.dev_run, args.holdout_run)
    else:
        result = rollback(workspace)
    import json
    print(json.dumps(result))
    return 1 if result.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
