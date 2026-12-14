# Code for lessons 4.3 and 4.4

Small scripts and two notebooks. Everything reads a finished Module 3 **run folder** and never
changes it. Outputs go to `runs/04-evaluation-observability-production/<run_id>/` at the repository root, which Git ignores.
No GPU is needed for any of it.

## Setup

You need two things: **your own MLflow**, and **a place to run the notebooks**. They are separate on
purpose: the MLflow Devlab does nothing else and can keep your traces between lessons.

### 1. Your MLflow

**Main path: an MLflow Devlab** (a small CPU Devlab that runs only MLflow 3.18), created from your
laptop. You need the [Nebius CLI](https://docs.nebius.com/cli/install) with a profile, `jq`,
`openssl` and `curl`.

```bash
export NEBIUS_PROFILE=<your profile>          # nebius profile list
export NEBIUS_PROJECT_ID=<your project-id>    # nebius config get parent-id -p <profile>
bash 04-evaluation-observability-production/code/devlab/mlflow_devlab.sh check    # CLI, profile, CPU catalog
bash 04-evaluation-observability-production/code/devlab/mlflow_devlab.sh secret   # your token: you run this, not an agent
bash 04-evaluation-observability-production/code/devlab/mlflow_devlab.sh up       # shows command and cost, asks, creates (~8 min)
```

`up` saves the address and your token in `~/.config/media-course/mlflow.env` (only you can read
it). Other commands: `status`, `ui` (opens the MLflow UI on http://127.0.0.1:5056 through a small
local proxy, because a browser cannot send the token), `stop`, `restart`, `down` (deletes it and
your traces). Using a coding agent? See [devlab/AGENT_PROMPT.md](devlab/AGENT_PROMPT.md).

If `plan` or `up` says your profile may not read the secret, your CLI profile is a service account: use
your user profile instead.

**Alternative: MLflow on your laptop**, if you run the notebooks on the same laptop:

```bash
uv sync --extra notebooks --extra tracing
uv run mlflow server --port 5000    # address: http://127.0.0.1:5000, no token
```

### 2. Where to run the notebooks

**On your laptop**, from the repository root, as in Module 3 plus the `tracing` extra:

```bash
uv sync --extra notebooks --extra tracing
uv run jupyter lab
```

**Or in a JupyterLab Devlab** (separate from the MLflow Devlab; a CPU platform is enough):

1. Create a Devlab from the **JupyterLab** template in the web console
   ([DevLabs quickstart](https://docs.nebius.com/serverless/quickstart/devlabs#web-console)). Pick a
   CPU platform. Copy and keep the **Jupyter token**. Leave **Bearer token authentication** off for
   this one: it sits in front of Jupyter. If you still have a JupyterLab Devlab from Module 1, you
   can use that one.
2. Open its HTTPS address, sign in with the Jupyter token, open a **Terminal** and run once:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source "$HOME/.local/bin/env"
   git clone https://github.com/DataTalksClub/production-ai-agents-for-media-generation.git
   cd production-ai-agents-for-media-generation
   uv sync --extra notebooks --extra tracing
   uv run python -m ipykernel install --user --name course-m4 --display-name "course (M4)"
   ```

   This block took 29 s, and the repository with its environment uses about 1 GiB of disk
   `[measured 2026-11-19, eu-north1, cpu-e2 2vcpu-8gb, JupyterLab 4.6.6 image]`.

3. Open `04-evaluation-observability-production/code/nb-tracing-mlflow.ipynb`, choose **Kernel → Change kernel →
   course (M4)** (on your laptop the default kernel is already the course's), and run it. The first cell asks for your MLflow address (`https://port5000-...`,
   from `mlflow_devlab.sh status`) and your token (the `MLFLOW_TRACKING_TOKEN` line of your env file
   on your laptop). It keeps them in `~/.config/media-course/mlflow.env` in the Devlab, readable
   only by you. Never paste the token into a cell or a chat.

**Tested path.** Tested 2026-11-19 on cpu-e2 2vcpu-8gb with `quay.io/jupyter/minimal-notebook:lab-4.6.6`,
against a separate MLflow Devlab. The template's default GPU image may not finish pulling on a small
CPU preset (it stayed in `IMAGE_PULLING` for over 15 minutes): use the lighter image or a larger
preset. The template's default 250 GiB disk bills for as long as the Devlab exists.

## Files

| File | What it does | Run it |
|---|---|---|
| `nb-tracing-mlflow.ipynb` | Lesson 4.3 end to end | Jupyter |
| `nb-production-readiness.ipynb` | Lesson 4.4 end to end | Jupyter |
| `trace_run.py` | Run folder → MLflow traces: one per picture, a span per step (text, image, judge), the verdict as feedback, the picture attached. Safe to run twice; `--replace` reloads | `uv run --extra tracing python 04-evaluation-observability-production/code/trace_run.py --run <run folder>` |
| `trace_metrics.py` | Traces → success rate, p95 time per asset, cost per accepted asset → `trace_metrics.json`; cross-checks `summary.json` | `uv run --extra tracing python 04-evaluation-observability-production/code/trace_metrics.py --run <run folder>` |
| `runfolder.py` | Checks a run folder and holds what the others share | |
| `module3.py` | Reads a Module 3 run folder: each picture becomes text, image and judge steps | |
| `prices.yaml` | Spot GPU and judge rates, for what your `summary.json` does not record | edit it |
| `trace_own_agent.py` | Capstone snippet: trace your own PydanticAI agent live | read it, adapt it |
| `slo.yaml` | Your three SLO targets, each with its reason | edit it |
| `slo.py` | Run vs `slo.yaml` → table in `slo.md`; `--check` exits 1 on a miss | `uv run python 04-evaluation-observability-production/code/slo.py --check --run <run folder>` |
| `scan_secrets.py` | Key-like strings in a run folder → `secrets_scan.json`; exits 1 on a hit; never prints a value | `uv run python 04-evaluation-observability-production/code/scan_secrets.py --run <run folder>` |
| `readiness.md`, `capstone_brief.md` | Templates you fill in | copy next to your outputs |
| `licences.md` | Model licences, read from the model cards on a stated date | add your models |
| `devlab/` | `mlflow_devlab.sh`, its browser proxy and the agent prompt | see Setup |

Settings: `MLFLOW_TRACKING_URI` (default `http://127.0.0.1:5000`) and `MLFLOW_TRACKING_TOKEN` (your
token, if any). The notebooks and `mlflow_devlab.sh` keep both in `~/.config/media-course/mlflow.env`;
load it in a terminal with `set -a; . ~/.config/media-course/mlflow.env; set +a`.

**Your own run.** Module 3 keeps half of a run on your laptop (`summary.json`, `before-resume.json`,
the judge's `reviews/`) in `03-batch-media-generation-at-scale/code/runs/<project>/<bucket>/<run_id>/`,
and the other half in your bucket (each Job group's `cards/` and `metrics_batch.json`). Copy the
bucket half in once, with the AWS CLI set up in lesson 1.4, and pass that folder as `--run`:

```bash
aws s3 sync s3://$BUCKET/runs/03-batch-media-generation-at-scale/<run_id>/ <your local run folder> \
  --exclude summary.json --exclude before-resume.json \
  --endpoint-url https://storage.eu-north1.nebius.cloud
```

The Homework 3 `summary.json` works as well as lesson 3.2's: the reader takes the resume proof and
`total_cost_usd` from either. Rates come from your `summary.json` when it records them (lessons 3.2
and 3.3 do), otherwise from [`prices.yaml`](prices.yaml): put the rates you used in Module 3 there.
No run yet? The fixture [`../data/m3-fake`](../data/README.md) has the same layout, with made-up
numbers; the notebooks use it by default.
