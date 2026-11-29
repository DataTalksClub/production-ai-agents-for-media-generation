"""Find leftover Endpoints, copy files from your bucket and record GPU costs (lessons 2.3-2.5).

It calls the `nebius` CLI from Module 1, so it uses your CLI profile, and the AWS CLI for the
bucket, also set up in Module 1. Every GPU use is added to `costs`, which lesson 2.5 adds up.
"""

import json
import os
import subprocess
from datetime import datetime

S3_ENDPOINT = os.getenv("S3_ENDPOINT_URL", "https://storage.eu-north1.nebius.cloud")


def nebius(*args: str) -> dict:
    """Run a nebius CLI command and return its JSON output."""
    result = subprocess.run(
        ["nebius", *args, "--format", "json"], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"nebius {' '.join(args[:3])}: {result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout.strip() else {}


def s3(*args: str) -> None:
    """Run an `aws s3` command against Nebius Object Storage."""
    subprocess.run(
        ["aws", "s3", *args, "--endpoint-url", S3_ENDPOINT],
        check=True, capture_output=True, text=True,
    )


# --- Costs: rate x seconds, as in Module 1, lesson 05 ---------------------------------------

costs = []


def add_cost(item: str, seconds: float, usd_per_hour: float, gen_s: float | None = None) -> None:
    """Record one GPU use. gen_s is the generation part; the rest is startup and model load."""
    costs.append({
        "item": item,
        "seconds": seconds,
        "gen_s": gen_s,
        "usd": seconds * usd_per_hour / 3600,
    })


def add_run_cost(run, result: dict, usd_per_hour: float) -> None:
    """Record one task run (lessons 2.4 and 2.5), once.

    Every attempt is a job, and every job is billed from its start to its end, so the seconds
    are summed over `run.attempts`: a preempted attempt counts too. gen_s is the generation
    time the function returned in `latency_s`; the rest is startup and model load.
    """
    item = f"{run.task} {run.name}"
    if any(c["item"] == item for c in costs):
        return  # a caller key returned a run we already recorded
    seconds = 0.0
    for attempt in run.attempts:
        if attempt["started_at"] and attempt["finished_at"]:
            started = datetime.fromisoformat(attempt["started_at"])  # "2026-11-02T10:30:46.16Z"
            finished = datetime.fromisoformat(attempt["finished_at"])
            seconds += (finished - started).total_seconds()
    add_cost(item, seconds, usd_per_hour, gen_s=sum(result["latency_s"]))


def print_costs() -> None:
    """One line per GPU use: how long it ran, how that splits, and what it cost.

    start + load is the VM start, the image pull and the model load: paid once per GPU start
    (the fixed cost F in Module 1, lesson 05). generation is the time spent making assets
    (the variable cost c per asset). An Endpoint only knows its total, so its split is "-".
    """
    w = max([22] + [len(c["item"]) for c in costs])  # a task run's name is longer
    print(f"{'GPU use':<{w}}  {'running, s':>10}  {'start + load, s':>15}  {'generation, s':>13}  {'USD':>7}")
    for c in costs:
        if c["gen_s"] is None:
            start_load, gen = "-", "-"
        else:
            start_load, gen = f"{c['seconds'] - c['gen_s']:.0f}", f"{c['gen_s']:.0f}"
        print(f"{c['item']:<{w}}  {c['seconds']:>10.0f}  {start_load:>15}  {gen:>13}  {c['usd']:>7.3f}")
    print(f"{'total':<{w}}  {'':>10}  {'':>15}  {'':>13}  {sum(c['usd'] for c in costs):>7.3f}")
    print()
    print("start + load: VM start, image pull and model load, paid once per GPU start.")
    print("generation: making the images or the video. An Endpoint only knows its total time.")


# --- Endpoints: find and delete the ones the agent left ------------------------------------
# Lesson 2.3 creates, starts, stops and deletes Endpoints with nebius-serverless (`ns.Endpoint`).
# The library can't list Endpoints, so finding leftovers by name stays here, with the CLI.

NAME_PREFIX = "agent-"  # every Endpoint the agent creates is named agent-<model>-<time>


def list_endpoints() -> list[tuple[str, str]]:
    """(ID, name) of every Endpoint in the project."""
    found = []

    def walk(data):
        if isinstance(data, dict):
            meta = data.get("metadata")
            if isinstance(meta, dict) and "id" in meta and "name" in meta:
                found.append((meta["id"], meta["name"]))
                return
            data = list(data.values())
        if isinstance(data, list):
            for item in data:
                walk(item)

    walk(nebius("ai", "endpoint", "list"))
    return found


def agent_endpoints() -> list[tuple[str, str]]:
    """(ID, name) of every Endpoint created here, whether this kernel still knows about it or not."""
    return [(i, name) for i, name in list_endpoints() if name.startswith(NAME_PREFIX)]


def delete_agent_endpoints() -> None:
    """Delete every agent-... Endpoint, then list again and print what's left."""
    for endpoint_id, name in agent_endpoints():
        nebius("ai", "endpoint", "delete", "--id", endpoint_id)
        print(f"deleted {name}")
    left = agent_endpoints()
    print(f"still there: {[name for _, name in left]}" if left else "no agent-... Endpoint left")
