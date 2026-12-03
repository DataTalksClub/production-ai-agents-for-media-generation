<p align="center">
  <img src="../images/module-3-cover.png" alt="Module 3, Make it scale: Batch Media Generation at Scale. Run, recover, optimize, control: batch Jobs, Spot GPUs with resume, cost per usable output and run limits. You ship Homework 3: Factory Scale Challenge" width="100%">
</p>

# Module 3: Batch Media Generation at Scale

In Module 1 you ran a worker over a list. In Module 2 you reviewed its pictures. Now split 25 orders across Spot GPUs, recover after an interruption, measure what each accepted picture costs, and decide when the worker should stop.

The lessons build on the CLI and bucket from [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md), the cost formulas from [1.5](../01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md), the GPU Job tools from [2.3](../02-multi-agent-media-workflows/03-gpu-tools.md), and the image judge from [2.4](../02-multi-agent-media-workflows/04-judge-loop.md).

> [!IMPORTANT]
> Homework 3 works with one available Spot GPU. Run batches one at a time, or overlap them within your existing quota. [How to check quota](01-batch-jobs.md#quotas-set-how-many-jobs-run-at-once)

> [!WARNING]
> If you stop a notebook early, cancel any active Jobs with `nebius ai job cancel <job_ID>` and stop any Endpoints you started. Each lesson Job has a timeout. Lesson 3.4 adds a spending limit before submission and checks it again during the run.

* Video Link (Coming Soon)
* Slides (Coming Soon)

<p align="center">
  <img src="../images/diagram-batch-scale.png" alt="Records fan out to Spot GPU workers that save progress after each record. An interrupted worker returns its records to the queue. Each result is written once to object storage, with a cost report. An interrupted run resumes and skips records that are already done" width="100%">
</p>

## Run from your own Nebius account

Run JupyterLab on your laptop as in Module 2. Your local Nebius CLI selects the project that runs the GPU Jobs. Your storage credentials let the notebook read the pictures in that project’s bucket. Lessons 3.3 and 3.4 also use Token Factory to judge the pictures.

**Already completed Modules 1 and 2 on this account?** Reuse the CLI profile and bucket from lesson 1.4 and the judge key from Module 2. [Start JupyterLab and check your account](#start-jupyterlab-and-check-your-account). If you only used the DevLab or browsed the bucket in the console, complete the laptop storage setup below. Module 3 reads the PNGs from Python.

### First time on this account

1. **Select the project for your Jobs.** In the [Nebius console](https://console.nebius.com/), select your course project and copy its project ID. Install the [Nebius CLI](https://docs.nebius.com/cli/install) if needed. In a new terminal, replace the example ID below with yours. Sign in with the course account when the browser opens. If you already created the profile, use `nebius profile activate filming` to select it. Compare the project ID printed in the terminal with the one in the console. [CLI profiles](https://docs.nebius.com/cli/configure)

   ```bash
   nebius profile create --profile filming --parent-id "PASTE_YOUR_PROJECT_ID"
   nebius profile current
   nebius config get parent-id
   ```

2. **Connect your course bucket.** In the same project, open **Storage → Object Storage** and select your Module 1 bucket, or choose **Create resource → Bucket**. The notebook needs S3-compatible credentials with read/write access, and the Job needs permission to mount the bucket read/write. Use the Module 1 service account’s access key ID and secret, or create a service account and access key using the [Object Storage quickstart](https://docs.nebius.com/object-storage/quickstart). The AWS CLI accepts these Nebius credentials. Enter them off camera.

   ```bash
   unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN NEBIUS_SUBNET_ID
   aws configure --profile filming
   export AWS_PROFILE=filming
   ```

   At the prompts enter the Nebius storage key ID, secret, bucket region, and `json`. Keep using this terminal. If your project has multiple subnets, set `NEBIUS_SUBNET_ID` to the subnet ID for this project. [Module 1 bucket setup](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#set-up-the-cli-and-the-bucket)

3. **Connect the judge before lesson 3.3.** Sign in to your [Token Factory project’s API keys page](https://tokenfactory.nebius.com/project/api-keys), choose **Create API key**, and save the key off camera. In your local `02-multi-agent-media-workflows/code/.env`, add or replace the `NEBIUS_API_KEY=your_token_factory_key` line. Keep the other entries in the file. The judge reads this file before the kernel environment, so replace an old account’s key here when switching accounts. In 3.3 and 3.4, **Check your account** prints the judge model the key can access and where the key was loaded from. Emma’s Job in 3.1 only needs the cloud project and bucket. [Module 2 setup](../02-multi-agent-media-workflows/README.md)

### Start JupyterLab and check your account

From the repository root, in the terminal with your course profile selected, run:

```bash
export BUCKET="your-course-bucket"
uv sync --extra notebooks
uv run jupyter lab
```

### Before you launch Emma’s first Job

1. Open the [3.1 notebook](code/nb-batch-jobs.ipynb) beside **Serverless AI → Jobs** in the Nebius console. Have the course bucket open in another tab.
2. Keep `LIVE = True` and run **Check your account**. Match **Jobs project** to the console project ID and **Bucket access verified** to the bucket name and region. Check **Nebius CLI profile** and **Storage profile** if you use more than one account. **Fresh run** identifies this take. At this point no Job has been submitted. For the parallel exercise later in 3.1, [check quota for two Spot GPUs](01-batch-jobs.md#quotas-set-how-many-jobs-run-at-once).
3. Under **Run Emma’s Job**, run just the cell that prints **Emma wants a telescope**. The picture it displays is the saved Module 1 illustration.
4. **Pause with the next cell visible:** `emma_job = batch.submit("emma", [emma])`. Running this cell starts the first paid Job of a fresh take. It requests one Spot H100, reads Emma’s prepared prompt, draws with Sana, and writes the new PNG to the bucket. The cell prints the Job ID so you can follow it in the console.

### Replay your own take

All four notebooks default to `LIVE = True`. Running live setup creates a fresh run ID. Within that take, rerunning a submission cell uses its existing Job receipt. To re-record a completed lesson, set `LIVE = False`, keep the same `run_name` (for example `"lesson31-run1"`), and run the notebook from the top. It reads your latest completed take for that lesson and name on this computer. Keep the local `code/runs/` folder. Choose a different name to keep another take selectable. If set, `COURSE_RUN_ID` overrides the notebook name. For the bundled examples in 3.3 and 3.4, use replay mode with the name `"course-example"` and leave the override unset.

## What you will learn

By the end of this module, you will be able to:

* Submit a GPU Job, check its status and retrieve its output, then split a batch across parallel Jobs and track which records completed
* Run batch work on Spot GPUs, save progress after each completed record, and resume an interrupted run without regenerating finished assets
* Measure startup and generation costs, compare one record per Job with several records sharing one model load, and pick the configuration with the lowest cost per usable output at your quality bar
* Set a spending limit, timeouts and a minimum acceptance rate, check that the run stops when a limit is breached, and report completion, failures, quality and cost

The lesson workers use Sana on a Spot H100 (`gpu-h100-sxm`). They run the text and illustration steps on the first 25 rows of the [prepared Module 1 dataset](../01-consistent-media-generation-on-serverless-gpus/assets/kids.csv). Each live notebook writes its own `summary.json` under `runs/03-batch-media-generation-at-scale/<run-id>/` in the bucket and in its local run folder. The standard Module 1 worker writes per-step timings to `metrics_batch.json` when it finishes. The custom 3.4 worker reports progress through checkpoint files. The judge writes live traces under Module 3’s `code/runs/judge/`.

## Live run costs

Live mode is the default in all four notebooks. Replaying a saved take is free. The following live estimates cover GPU time and, where applicable, review tokens. Check current rates for your region before starting a fresh run. [Spot prices](https://docs.nebius.com/signup-billing/spot-prices) · [Compute prices](https://docs.nebius.com/compute/resources/pricing)

| Lesson | Live work | Estimated cost |
|---|---|---|
| 3.1 | Emma’s Job followed by two parallel Jobs | TODO(author): supply the measured wall time and estimated cost of the 3.1 live run. |
| 3.2 | One interrupted Job and one recovery Job | TODO(author): supply the measured wall time and estimated cost of the 3.2 live run. |
| 3.3 | 31 planned Jobs plus one recovery in the recording | About $3.03. [Recorded comparison](assets/batch-costs/recording.json) |
| 3.4 | One Job supervised at five-picture checkpoints | About $0.10. [Recorded run](assets/run-limits/recording.json) |

## Lessons

* [3.1 Batch Generation with Serverless Jobs](01-batch-jobs.md)
* [3.2 Spot GPUs and Surviving Interruptions](02-spot-and-interruption.md)
* [3.3 Reducing Media Generation Costs](03-optimizing-cost.md)
* [3.4 Keeping Batch Runs Within Limits](04-run-limits.md)

## Homework 3: Factory Scale Challenge

### From the lessons to the homework

Use the same worker steps as lesson 3.1, `--step text --step illustration`, to draw one picture for each of the [200 homework orders](../examples/mediafactory/data/kids.csv). Prepare each order’s `wish`, `greeting` and `prompt` as text. Split the rows into groups that fit your Spot quota. One available GPU can run them in sequence.

Interrupt one Job after it saves a few pictures. Give its replacement only the missing orders and use the worker’s output to show which IDs it drew. Voice and video are optional extensions after the illustration run.

Choose and justify your own minimum acceptance rate. In 3.3, the judge passed only 12 of 25 pictures. Copying the 70% floor stops the recorded 3.4 run after five. Submit one homework `summary.json` covering all attempts, including elapsed time, total cost, review counts and proof of resume. The [homework instructions and summary template](../cohorts/2026/homework/03-batch-media-generation-at-scale/homework.md#summaryjson-template) define the fields and how to compute them.

## Capstone Step

Run your own records through your capstone pipeline on 100 records (10 for video) with one interruption → resume. Keep `summary.json`: it is your capstone cost report. See [projects](../projects).

# Community Notes

Did you take notes? You can share them here:

* Add your notes here!
