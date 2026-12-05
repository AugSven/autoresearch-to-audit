"""Persistent job state with a bounded training subprocess."""
import subprocess
import sys
import time

from . import core
from .service import ROOT, Workspace


def run(root, identifier):
    workspace = Workspace(root)
    path = workspace.path("jobs", identifier)
    request = core.read_json(path.with_name("request.json"))
    budget = request["budget_seconds"]
    workspace.job_state(identifier, "running", deadline=time.time() + budget + 2)
    try:
        subprocess.run([sys.executable, "-B", "-m", "auditresearch.jobs", "fit",
                        root, identifier], cwd=ROOT, timeout=budget, check=True)
    except subprocess.TimeoutExpired:
        workspace.job_state(identifier, "failed", reason="training_budget_exceeded")
    except (OSError, subprocess.CalledProcessError):
        workspace.job_state(identifier, "failed", reason="training_failed")
    else:
        workspace.job_state(identifier, "succeeded", candidate_id=identifier)


def fit(root, identifier):
    workspace = Workspace(root)
    path = workspace.path("jobs", identifier)
    request = core.read_json(path.with_name("request.json"))
    dataset = workspace.path("datasets", request["dataset_id"])
    source = dataset.with_name("sft.jsonl")
    manifest = core.read_json(dataset)
    sha = core.digest(source)
    if sha != manifest["sha256"]:
        raise ValueError("training dataset hash mismatch")
    if request["backend"] == "cpu":
        import json
        examples = [{"messages": [entry["messages"][0]["content"]],
                     "decision": json.loads(entry["messages"][1]["content"])["decision"]}
                    for entry in core.rows(source)]
        model = core.train(examples, sha)
    else:
        from .lora import train_adapter
        model = train_adapter(source, path.with_name("adapter"), request["settings"], request["seed"])
    model.update(version=identifier, dataset_sha256=sha, policy_version=manifest["policy_version"],
                 seed=request["seed"])
    temporary = path.with_name("model.tmp")
    core.write_json(temporary, model)
    temporary.replace(path.with_name("model.json"))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
