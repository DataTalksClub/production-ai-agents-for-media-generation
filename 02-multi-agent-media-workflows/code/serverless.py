"""Run Serverless Jobs, find leftover Endpoints and record GPU costs (lessons 2.3-2.5).

It calls the `nebius` CLI from Module 1, so it uses your CLI profile, and the AWS CLI for the
bucket, also set up in Module 1. Every GPU use is added to `costs`, which lesson 2.5 adds up.
"""

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"  # the Module 1 worker: Sana and Wan2.2
JOB_GEN = Path(__file__).with_name("job_gen.py")  # the script the Job runs
S3_ENDPOINT = os.getenv("S3_ENDPOINT_URL", "https://storage.eu-north1.nebius.cloud")
FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}  # a Job in one of these states won't change


def nebius(*args: str) -> dict:
    """Run a nebius CLI command and return its JSON output."""
    result = subprocess.run(
        ["nebius", *args, "--format", "json"], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"nebius {' '.join(args[:3])}: {result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout.strip() else {}


def find(data, key: str):
    """The first value for `key` anywhere in the CLI's nested JSON."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        data = list(data.values())
    if isinstance(data, list):
        for item in data:
            value = find(item, key)
            if value is not None:
                return value
    return None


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


def print_costs() -> None:
    """One line per GPU use: how long it ran, how that splits, and what it cost.

    start + load is the VM start, the image pull and the model load: paid once per GPU start
    (the fixed cost F in Module 1, lesson 05). generation is the time spent making assets
    (the variable cost c per asset). An Endpoint only knows its total, so its split is "-".
    """
    print(f"{'GPU use':<22}  {'running, s':>10}  {'start + load, s':>15}  {'generation, s':>13}  {'USD':>7}")
    for c in costs:
        if c["gen_s"] is None:
            start_load, gen = "-", "-"
        else:
            start_load, gen = f"{c['seconds'] - c['gen_s']:.0f}", f"{c['gen_s']:.0f}"
        print(f"{c['item']:<22}  {c['seconds']:>10.0f}  {start_load:>15}  {gen:>13}  {c['usd']:>7.3f}")
    print(f"{'total':<22}  {'':>10}  {'':>15}  {'':>13}  {sum(c['usd'] for c in costs):>7.3f}")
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


# --- Jobs: submit, check, download; IDs and inputs saved in jobs.json -----------------------


class Jobs:

    def __init__(self, bucket: str, usd_per_hour: float = 0.0, preemptible: bool = True,
                 ledger: str = "jobs.json"):
        self.bucket = bucket
        self.usd_per_hour = usd_per_hour
        self.preemptible = preemptible
        self.path = Path(ledger)
        self.jobs = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self) -> None:
        self.path.write_text(json.dumps(self.jobs, indent=2))

    def submit(self, kind: str, prompt: str | list[str], image_path: str | None = None) -> str:
        """Start a Job that makes one image ('image'), one image per prompt ('images', prompt is
        a list) or one video ('video'). Returns the Job ID right away."""
        name = f"{kind}-{datetime.now():%Y%m%d-%H%M%S}"
        folder = f"jobs/{name}"
        request = {"kind": kind, "out": f"/data/{folder}"}
        request["prompts" if kind == "images" else "prompt"] = prompt
        if image_path:
            s3("cp", image_path, f"s3://{self.bucket}/{folder}/keyframe.png")
            request["image"] = f"/data/{folder}/keyframe.png"

        local = Path("out/jobs") / name
        local.mkdir(parents=True, exist_ok=True)
        request_file = (local / "request.json").resolve()
        request_file.write_text(json.dumps(request))

        if self.preemptible:
            pricing = ["--preemptible", "--follows-spot-price"]
        else:
            pricing = ["--on-demand"]
        created = nebius(
            "ai", "job", "create", "--name", name, "--image", WORKER_IMAGE,
            "--platform", "gpu-h100-sxm", "--preset", "1gpu-16vcpu-200gb", "--disk-size", "500Gi",
            *pricing, "--timeout", "1h", "--restart-policy", "never",
            "--volume", f"{self.bucket}:/data:rw",
            "--inject-file", f"{JOB_GEN.resolve()}:/job/job_gen.py",
            "--inject-file", f"{request_file}:/job/request.json",
            "--container-command", "python", "--args", "/job/job_gen.py /job/request.json",
        )
        job_id = find(created, "resource_id") or find(created, "id")

        self.jobs[job_id] = {
            "name": name, "kind": kind, "prompt": prompt, "image_path": image_path,
            "folder": folder, "submitted_at": time.time(), "state": "SUBMITTED",
        }
        self.save()
        return job_id

    def status(self, job_id: str) -> str:
        job = nebius("ai", "job", "get", "--id", job_id)
        state = find(job.get("status", job), "state")
        record = self.jobs[job_id]
        record["state"] = state
        if state in FINAL and "finished_at" not in record:
            record["finished_at"] = time.time()  # first time we see it done: up to one poll late
        self.save()
        return state

    def wait(self, job_id: str, poll_s: float = 30) -> str:
        while (state := self.status(job_id)) not in FINAL:
            time.sleep(poll_s)
        return state

    def download(self, job_id: str) -> str | list[str]:
        """Copy the Job's output from the bucket and record its cost once. Returns the local path,
        or a list of paths for an 'images' Job."""
        record = self.jobs[job_id]
        if record["kind"] == "images":
            filenames = [f"image-{i}.png" for i in range(len(record["prompt"]))]
        else:
            filenames = ["image.png" if record["kind"] == "image" else "video.mp4"]
        local = Path("out/jobs") / record["name"]
        for f in [*filenames, "metrics.json"]:
            s3("cp", f"s3://{self.bucket}/{record['folder']}/{f}", str(local / f))

        item = f"{record['kind']} job {job_id[-6:]}"
        if not any(c["item"] == item for c in costs):
            metrics = json.loads((local / "metrics.json").read_text())
            seconds = record["finished_at"] - record["submitted_at"]
            add_cost(item, seconds, self.usd_per_hour, gen_s=sum(metrics["latency_s"]))
        paths = [str(local / f) for f in filenames]
        return paths if record["kind"] == "images" else paths[0]

    def cancel(self, job_id: str) -> str:
        nebius("ai", "job", "cancel", "--id", job_id)
        return self.status(job_id)

    def cancel_unfinished(self) -> list[str]:
        """Cancel every Job in jobs.json that hasn't ended yet. Returns their IDs."""
        cancelled = []
        for job_id, record in self.jobs.items():
            if record["state"] not in FINAL and self.status(job_id) not in FINAL:
                self.cancel(job_id)
                cancelled.append(job_id)
        return cancelled
