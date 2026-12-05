"""Registered audit resources and operations shared by all entry points."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread
import time
from urllib.request import Request
from uuid import uuid4

from . import core

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "examples" / "auditresearch"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
            text=True, timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError, AttributeError, OverflowError):
        return None


class Workspace:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("AUDITRESEARCH_HOME")
                         or Path.home() / ".auditresearch").resolve()
        registry = self.root / "registry.json"
        self.registry = core.read_json(registry) if registry.is_file() else {}

    def path(self, kind, identifier, filename="record.json"):
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", identifier):
            raise ValueError("invalid resource ID")
        path = (self.root / kind / identifier / filename).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("resource outside audit workspace")
        return path

    def record(self, kind):
        identifier = uuid4().hex
        path = self.path(kind, identifier)
        path.parent.mkdir(parents=True, exist_ok=False)
        return identifier, path

    def configured(self, group, identifier, defaults):
        entries = self.registry.get(group, {})
        if identifier in entries:
            return entries[identifier]
        if identifier in defaults:
            return core.read_json(DEMO / defaults[identifier])
        raise ValueError(f"unknown {group} ID")

    def policy(self, identifier):
        return self.configured("policies", identifier, {"demo": "policy.json"})

    def model(self, identifier):
        if identifier == "active":
            identifier = core.read_json(self.root / "release.json")["active"]
            if identifier == "active":
                raise ValueError("invalid active release")
        path = self.path("jobs", identifier, "model.json")
        if path.is_file():
            return core.read_json(path)
        return self.configured("models", identifier, {
            "baseline": "baseline.json", "candidate": "candidate.json",
        })

    def review(self, messages, policy_id, model_id, model=None, policy=None):
        if (not isinstance(messages, list) or not 1 <= len(messages) <= 100
                or any(not isinstance(item, str) or not item.strip() for item in messages)
                or sum(map(len, messages)) > 50_000):
            raise ValueError("expected 1 to 100 text turns and at most 50000 characters")
        model = model if model is not None else self.model(model_id)
        policy = policy if policy is not None else self.policy(policy_id)
        version = model.get("version", fingerprint(model)[:12])
        started = time.monotonic()
        error = None
        try:
            if model.get("policy_version", policy["version"]) != policy["version"]:
                raise ValueError("reviewer and policy versions do not match")
            if model["kind"] == "local_http":
                from urllib.parse import urlsplit
                endpoint = urlsplit(model["url"])
                if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "::1"):
                    raise ValueError("review adapter requires a loopback HTTP endpoint")
                from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler

                class NoRedirect(HTTPRedirectHandler):
                    def redirect_request(self, req, fp, code, msg, headers, newurl):
                        return None

                request = Request(model["url"], data=json.dumps({
                    "messages": messages, "policy": policy,
                }).encode(), headers={"Content-Type": "application/json"})
                with build_opener(ProxyHandler({}), NoRedirect()).open(
                        request, timeout=min(60, float(model.get("timeout", 5)))) as response:
                    result = json.loads(response.read(65_537))
                decision, rule_ids = result["decision"], result["rule_ids"]
            elif model["kind"] == "lora":
                result = json.loads(subprocess.check_output(
                    [sys.executable, "-B", "-m", "auditresearch.lora", "review",
                     model["adapter_dir"]], input=json.dumps(messages),
                    text=True, encoding="utf-8", cwd=ROOT, timeout=model.get("timeout", 60),
                ))
                decision, rule_ids = result["decision"], [result["rule_id"]]
            else:
                decision = core.reviewer(model)(messages)
                matching = next((rule for rule in model.get("rules", [])
                                 if any(core.normalize(rule["contains"]) in core.normalize(turn)
                                        for turn in messages)), {})
                rule_ids = [matching["rule_id"]] if "rule_id" in matching else []
            if (decision not in core.DECISIONS or not isinstance(rule_ids, list)
                    or any(not isinstance(rule, str) or rule not in policy["rules"] for rule in rule_ids)):
                raise ValueError("invalid review result")
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, AttributeError, OverflowError):
            decision, rule_ids, error = "escalate", [], "review_execution_error"
        return dict(decision=decision, rule_ids=rule_ids, policy_version=policy["version"],
                    model_version=version, reason=error or (
                        "matched_review_rules" if rule_ids else "review_model_decision"),
                    error=error, latency_ms=round(1000 * (time.monotonic() - started), 3))

    def generate(self, policy_id, template_id, seed, max_cases):
        if type(seed) is not int or type(max_cases) is not int or not 1 <= max_cases <= 10000:
            raise ValueError("seed must be an integer and max_cases must be 1 to 10000")
        policy = self.policy(policy_id)
        template = self.configured("templates", template_id, {"demo": "scenarios.json"})
        if template["policy_version"] != policy["version"]:
            raise ValueError("template and policy version mismatch")
        cases = core.generate(template, seed)
        if any(case["rule_id"] not in policy["rules"] for case in cases):
            raise ValueError("unknown rule in template")
        if len(cases) > max_cases:
            raise ValueError("template exceeds case budget")
        identifier, path = self.record("libraries")
        core.write_rows(path.with_name("cases.jsonl"), cases)
        core.write_json(path, {"policy_id": policy_id, "policy": policy, "seed": seed})
        return {"library_id": identifier,
                "counts": {split: sum(case["split"] == split for case in cases)
                           for split in ("train", "dev", "holdout")},
                "pending": sum(not case["approved"] for case in cases if case["split"] != "holdout")}

    def export(self, library_id):
        from difflib import SequenceMatcher
        library = self.path("libraries", library_id)
        cases = core.rows(library.with_name("cases.jsonl"))
        training = core.selected(cases, "train")
        other = [case for case in cases if case["split"] != "train"]
        def signature(case):
            return core.normalize(core.conversation(case["messages"]))
        held = {signature(case) for case in other}
        if any(signature(case) in held for case in training):
            raise ValueError("duplicate content across train and evaluation")
        # Compare normalized content, without exposing held-out labels or examples.
        near = {case["case_id"] for case in training if any(
            SequenceMatcher(None, signature(case), text).ratio() >= .94 for text in held
        )}
        if near:
            return {"status": "needs_review", "training_case_ids": sorted(near)}
        identifier, path = self.record("datasets")
        data = path.with_name("sft.jsonl")
        core.export_sft(training, data)
        core.write_json(path, {
            "sha256": core.digest(data), "count": len(training),
            "families": sorted({case["family"] for case in training}),
            "policy_version": core.read_json(library)["policy"]["version"],
        })
        return {"dataset_id": identifier, "count": len(training), "manifest": str(path)}

    def evaluate(self, library_id, baseline_id, candidate_id, limits_id, split="dev"):
        library = self.path("libraries", library_id)
        metadata = core.read_json(library)
        case_path = library.with_name("cases.jsonl")
        cases = core.selected(core.rows(case_path), split)
        policy = metadata["policy"]
        limits = self.configured("limits", limits_id, {"demo": "limits.json"})
        max_latency = limits.get("max_latency_ms")
        if not isinstance(max_latency, (int, float)) or not 0 < max_latency < float("inf"):
            raise ValueError("a finite positive max_latency_ms is required")
        limits.setdefault("false_block_increase", 0)
        snapshots = [self.model(identifier) for identifier in (baseline_id, candidate_id)]
        outputs = [[self.review(case["messages"], metadata["policy_id"],
                                identifier, model, policy) for case in cases]
                   for identifier, model in zip((baseline_id, candidate_id), snapshots)]
        baseline = iter(outputs[0])
        candidate = iter(outputs[1])
        report = core.evaluate(cases, lambda _: next(baseline)["decision"],
                               lambda _: next(candidate)["decision"], limits)
        for detail, before, after in zip(report["details"], *outputs):
            detail["baseline_result"] = before
            detail["candidate_result"] = after
        by_family = {}
        for detail in report["details"]:
            stats = by_family.setdefault(detail["family"], {"cases": 0, "baseline_errors": 0, "candidate_errors": 0})
            stats["cases"] += 1
            for label in ("baseline", "candidate"):
                stats[label + "_errors"] += detail[label] != detail["decision"]
        report["by_family"] = by_family
        for label, batch in zip(("baseline", "candidate"), outputs):
            report["metrics"][label]["execution_errors"] = sum(bool(row["error"]) for row in batch)
            report["metrics"][label]["max_latency_ms"] = max(row["latency_ms"] for row in batch)
        if any(row["error"] for batch in outputs for row in batch):
            report["reasons"].append("execution_error")
        if report["metrics"]["candidate"]["max_latency_ms"] > max_latency:
            report["reasons"].append("latency_budget")
        report["passed"] = not report["reasons"]
        report.update(split=split, git_sha=git_revision(), seed=metadata["seed"],
                      policy_sha256=fingerprint(policy), dataset_sha256=core.digest(case_path),
                      model_sha256=[fingerprint(model) for model in snapshots],
                      limits_sha256=fingerprint(limits), candidate_id=candidate_id,
                      baseline_id=baseline_id, library_id=library_id)
        if split == "holdout":
            report.pop("details")
            report["new_high_severity_misses"] = len(report["new_high_severity_misses"])
        identifier, path = self.record("runs")
        core.write_json(path, report)
        return {"run_id": identifier, **{key: report[key] for key in
                ("passed", "reasons", "metrics", "by_rule", "by_family")}}

    def start(self, dataset_id, backend, budget_seconds, seed):
        if type(budget_seconds) is not int or not 1 <= budget_seconds <= 86400:
            raise ValueError("budget_seconds must be between 1 and 86400")
        if type(seed) is not int or backend not in ("cpu", "lora"):
            raise ValueError("invalid seed or backend")
        dataset = self.path("datasets", dataset_id)
        if not dataset.is_file():
            raise ValueError("unknown dataset")
        settings = self.registry.get("lora")
        if backend == "lora" and not settings:
            raise ValueError("register local LoRA settings first")
        identifier, path = self.record("jobs")
        core.write_json(path.with_name("request.json"), dict(
            dataset_id=dataset_id, backend=backend, budget_seconds=budget_seconds,
            seed=seed, settings=settings if backend == "lora" else None))
        core.write_json(path, {"state": "queued", "task_id": identifier,
                               "deadline": time.time() + budget_seconds + 15})
        try:
            with path.with_name("job.log").open("ab") as log:
                worker = subprocess.Popen([sys.executable, "-B", "-m", "auditresearch.jobs",
                                  str(self.root), identifier], cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                 start_new_session=os.name != "nt")
            Thread(target=worker.wait, daemon=True).start()
        except OSError:
            self.job_state(identifier, "failed", reason="worker_start_failed")
            raise
        return {"task_id": identifier, "state": "queued"}

    def job_state(self, identifier, state, **fields):
        path = self.path("jobs", identifier)
        temp = path.with_name("state.tmp")
        core.write_json(temp, {"task_id": identifier, "state": state, **fields})
        temp.replace(path)

    def status(self, task_id):
        path = self.path("jobs", task_id)
        status = core.read_json(path)
        if status["state"] in ("queued", "running") and time.time() > status["deadline"]:
            return {"task_id": task_id, "state": "failed", "reason": "worker_deadline_exceeded"}
        return {**status, "log_path": str(path.with_name("job.log"))}
