"""Chạy S1/S2 trên Colab và tóm tắt bằng chứng từ các run."""

import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from rlvr.evidence import read_json, read_jsonl, verify_files
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line


def run_training(root, name, variant, *extra):
    run_dir = root / "results" / name
    adapter_dir = root / "adapters" / name
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        subprocess.run([
            sys.executable, "-m", "gpu.run", "--action", "train",
            "--variant", variant, "--precision", "fp16", "--seed", "22",
            "--run-dir", str(run_dir), "--adapter-dir", str(adapter_dir), *extra,
        ], check=True)
    return run_dir


def summarize_run(run_dir, variant, control):
    manifest = read_json(run_dir / "manifest.json")
    entry = manifest["train"][variant]
    for field in ("seed", "model", "revision", "data_sha256", "training_ids"):
        if entry[field] != control[field]:
            raise ValueError(f"{run_dir}: {field} khác run GRPO đối chứng.")
    if entry["smoke"] or entry["config"]["max_steps"] != control["config"]["max_steps"]:
        raise ValueError(f"{run_dir}: số bước train khác run đối chứng.")
    verify_files(run_dir, manifest["files"])
    logs = read_jsonl(run_dir / f"{variant}_log.jsonl")
    if [row["step"] for row in logs] != list(range(1, entry["config"]["max_steps"] + 1)):
        raise ValueError(f"{run_dir}: log thiếu bước train.")
    rollouts = read_jsonl(run_dir / f"{variant}_rollouts.jsonl")
    metrics = {
        "steps": len(logs),
        "rollout_count": len(rollouts),
        "reward_first5": mean(row["reward"] for row in logs[:5]),
        "reward_last5": mean(row["reward"] for row in logs[-5:]),
        "rollout_c1_accuracy": mean(
            verify_final_line(row["text"], row["answer"], row["truncated"]) for row in rollouts
        ),
    }
    events = entry["dynamic_sampling"]
    if events is not None:
        metrics.update(
            generated=sum(event["groups_generated"] for event in events),
            discarded=sum(
                event["groups_generated"] - len(event["kept"]) - len(event["filled"])
                for event in events
            ),
            replenished=sum(sum(event["round_groups"][1:]) for event in events),
            fallback_fill=sum(len(event["filled"]) for event in events),
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    control_dir = Path("results/own")
    control = read_json(control_dir / "manifest.json")["train"]["grpo"]
    if args.summarize_only:
        weak_dir = args.output_dir / "results/extra-weak"
        online_dir = args.output_dir / "results/abl_online_sampling"
    else:
        weak_dir = run_training(args.output_dir, "extra-weak", "weak")
        online_dir = run_training(
            args.output_dir, "abl_online_sampling", "grpo",
            "--override", "configs/ablation/online_sampling.yaml",
        )
    summary = {
        "grpo_control": summarize_run(control_dir, "grpo", control),
        "s1": {
            "weak_train": summarize_run(weak_dir, "weak", control),
            "fpr_on_hack_bank": false_positive_rates(read_jsonl("data/hack_bank.jsonl")),
        },
        "s2": summarize_run(online_dir, "grpo", control),
    }
    output = args.output_dir / "bonus_gpu_summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
