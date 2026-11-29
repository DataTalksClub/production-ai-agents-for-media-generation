---
video_url: ""
code:
  - label: The agent starts and stops an Endpoint, and makes keyframe options in a Job (notebook)
    path: code/03-gpu-tools.ipynb
  - label: Find leftover Endpoints, record costs (and the Jobs helper for 2.4)
    path: code/serverless.py
  - label: The script a Job runs to make images or one video
    path: code/job_gen.py
  - label: view_image and NamedCallback from 2.2
    path: code/agent_utils.py
prev_url: 02-agent.md
next_url: 04-long-running-tools.md
---

# 2.3 Starting and Stopping GPUs from the Agent

> ⚠️ **Read this first**
>
> 💸 **Prices here are examples only.** They come from our price checks on the dates shown, and what you pay can differ: prices change, and spot prices can change every 15 minutes. For real prices, see [Compute pricing](https://docs.nebius.com/compute/resources/pricing) and [spot prices](https://docs.nebius.com/signup-billing/spot-prices).
>
> ⚠️ **Remove all running resources after the lesson to prevent bills.** Stop or delete every Endpoint, Job and DevLab you started, even after a failed run, and delete bucket data you no longer need. An Endpoint or DevLab keeps billing while it runs, even when idle.

In 2.1 we created the Sana and Wan2.2 Endpoints in the console, and they kept running. An Endpoint bills while it's `RUNNING`, even when nobody calls it. In this lesson the agent gets the GPU itself: it starts a Sana Endpoint, makes the keyframe for the ad, and stops the Endpoint when it's done. Our code deletes every Endpoint the run created, whatever happens to the agent. Then the agent makes keyframe options with a Job, a GPU that stops by itself. The video comes back in 2.4.

> **Coming from 2.1–2.2: delete your two Endpoints.** From this lesson on, the agent creates its own Endpoints, so you don't need the Sana and Wan2.2 Endpoints from 2.1 anymore. Delete them in the console, or with the CLI:
>
> ```bash
> nebius ai endpoint list
> nebius ai endpoint delete --id <endpoint-id>
> ```
>
> Your `.env` doesn't need Endpoint IDs either: the agent's Endpoints get their URLs and tokens in code.

You're done when you have:

- a run where the agent calls `start_endpoint`, `generate_image`, `view_image` and `stop_endpoint`;
- an interrupted run after which `nebius ai endpoint list` shows no `agent-...` Endpoint;
- a run where the agent picks a keyframe from options made in one Job, with nothing left running afterwards.

**Time and cost.** About 30 minutes of work, plus waiting: every Endpoint the agent creates starts from scratch, and so does every Job. You pay for two short-lived Sana Endpoints, one in section 1 and one in section 2, and one or two Jobs, all on spot H100s. `print_costs()` in the notebook shows what your runs cost at the prices you set.

## Setup

You need:

- 2.1 and 2.2 done: the Token Factory key in `.env`, and the two 2.1 Endpoints deleted (see the note at the top);
- from Module 1, the `nebius` CLI and the AWS CLI, as in [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#set-up-the-cli-and-the-bucket);
- a bucket for the Jobs: your bucket from Module 1 or a new one, see "A bucket for the Jobs" below.

In your project folder from 2.1, add [`nebius-serverless`](https://mnrozhkov.github.io/nebius-serverless/), a Python library for Serverless Endpoints and Jobs. It uses your `nebius` CLI profile from Module 1. It's an open-source project, not an official Nebius product.

```bash
uv add "nebius-serverless>=0.2.0,<0.3"
```

Then download the helpers and the notebook:

```bash
wget https://raw.githubusercontent.com/DataTalksClub/production-ai-agents-for-media-generation/main/02-multi-agent-media-workflows/code/serverless.py
wget https://raw.githubusercontent.com/DataTalksClub/production-ai-agents-for-media-generation/main/02-multi-agent-media-workflows/code/job_gen.py
wget https://raw.githubusercontent.com/DataTalksClub/production-ai-agents-for-media-generation/main/02-multi-agent-media-workflows/code/agent_utils.py
wget https://raw.githubusercontent.com/DataTalksClub/production-ai-agents-for-media-generation/main/02-multi-agent-media-workflows/code/03-gpu-tools.ipynb
```

- [`serverless.py`](code/serverless.py) finds `agent-...` Endpoints left behind, copies files from your bucket and records what each GPU use costs. It calls the `nebius` CLI and the AWS CLI, set up in Module 1. Its `Jobs` class comes back in 2.4.
- [`job_gen.py`](code/job_gen.py) is the script a Job runs. The notebook copies it into the Job, so it only has to be next to the notebook.
- [`agent_utils.py`](code/agent_utils.py) has `view_image` and `NamedCallback` from 2.2, unchanged, so the notebook can import them.

**A bucket for the Jobs.** A Job writes its images to an Object Storage bucket, and the notebook copies them to your laptop with the AWS CLI. Either works:

- **Reuse your bucket from Module 1.** The AWS CLI is already set up for it, as in [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#set-up-the-cli-and-the-bucket). The Jobs write to `jobs/` in it, next to your Module 1 runs.
- **Create a new one**, for example to keep this module's files apart:

  ```bash
  nebius storage bucket create --name <your-bucket>
  ```

  If the AWS CLI isn't set up yet, set it up with an access key, as in the [Object Storage quickstart](https://docs.nebius.com/object-storage/quickstart).

Either way, check that the AWS CLI can reach the bucket:

```bash
aws s3 ls s3://<your-bucket> --endpoint-url https://storage.eu-north1.nebius.cloud
```

Add the bucket's name to `.env`, the name only, without `s3://`:

```bash
BUCKET=<your-bucket>
```

If your bucket isn't in `eu-north1`, also set `S3_ENDPOINT_URL`, as in [`.env.example`](code/.env.example).

**Prices.** To see what a run costs, the notebook needs the price per hour of each GPU. Like in [1.5](../01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md), we count the GPU price only. The notebook's "Prices" cell has the prices we used:

- `sana` Endpoint and Jobs, H100: $2.07/h, spot price on 2026-11-14, from 1.5.

Change them to today's prices. Spot prices change often: check [today's spot price](https://docs.nebius.com/signup-billing/spot-prices).

<!-- Spot price from 1.5 (H100, 2026-11-14), https://docs.nebius.com/signup-billing/spot-prices. Check before recording. -->

Open [`03-gpu-tools.ipynb`](code/03-gpu-tools.ipynb) and run section 0, "Setup". It sets up the model from 2.2 and imports `view_image` and `NamedCallback` from `agent_utils.py`, so the notebook runs on its own.

## An Endpoint the agent starts and stops

What the agent decides and what our code decides:

- **The agent decides** when it needs the GPU: when to start the Endpoint and when to stop it.
- **Our code decides** everything that costs money or touches credentials: the container image, the GPU and the disk, the auth token, at most one Endpoint per model, and deleting it at the end.

In `nebius-serverless`, `ns.Endpoint(...)` takes the same settings as `nebius ai endpoint create`, as Python arguments. The notebook's `start_endpoint` tool writes them out in full: the container image of the Sana [template](https://github.com/nebius/serverless-ai-cookbook/blob/main/templates/endpoint-sana/README.md) from 2.1, port 8000, `gpu='h100'`, `pricing='spot'`, a 500 GiB disk. Spot is cheaper than the regular price, but Nebius can take the GPU back. Then the Endpoint stops, and the run fails: see "Common failures" below. For a run that must not be interrupted, use `pricing='on-demand'`, at the regular price. The Endpoint is named `agent-sana-<time>`.

The Endpoint has four calls:

- `create()` creates the Endpoint with token auth and returns as soon as Nebius gives back its ID. The library makes the token, so it never reaches the prompt.
- `wait('30m', probe='/v1/models')` waits until the server answers on `/v1/models`. `RUNNING` only means the container started, not that the model is loaded. While it waits, the library prints every state change of the Endpoint, so you see where the time goes. After 30 minutes it gives up with a `WaitTimeout`.
- `stop()` stops it, and `start()` starts it again at the same URL.
- `delete()` deletes it.

The agent gets two tools:

- `start_endpoint(model)` creates the Endpoint the first time, starts it again if the agent stopped it, and waits until it's ready. If it's already running, it's reused instead of creating a second GPU.
- `stop_endpoint(model)` stops it.

`model` can only be `'sana'`: the argument's type is `Literal['sana']`, so PydanticAI refuses any other name. A second model would mean a second set of settings in `start_endpoint`. The image tool from 2.1 now uses the Endpoint the agent started. If it isn't running, the tool tells the agent to call `start_endpoint` first.

Why stop and not delete? A stopped Endpoint isn't billed for its GPU, and it keeps its configuration and URL, so the agent can start it again if it needs another image ([Stop and start](https://docs.nebius.com/serverless/maintenance/stop-start)). But its disk is released: starting it again pulls the image and loads the model from scratch, so a restart takes about as long as the first start.

Run section 1 of the notebook, "An Endpoint the agent starts and stops". The callback shows the order of the tool calls, and `wait()` adds the state changes:

<!-- TODO live run: replace with the real output, including the library's state lines -->

```text
TOOL CALL (media_agent): start_endpoint({"model": "sana"})
Created agent-sana-2026...: ...
... state changes while the Endpoint starts ...
TOOL CALL (media_agent): generate_image({"prompt": "..."})
TOOL CALL (media_agent): view_image({"path": "out/....png"})
TOOL CALL (media_agent): stop_endpoint({"model": "sana"})
```

The agent starts the GPU right before it needs it and stops it right after. Our code counts only the time it runs: from create (or start) to stop. `print_costs()` turns that into dollars:

<!-- TODO live run: replace with the real output -->

```text
GPU use                 running, s  start + load, s  generation, s      USD
sana endpoint                  ...                -              -      ...
total                                                                   ...
```

`running` is how long the GPU ran, and `USD` is that time at the price per hour you set. For an Endpoint we only know the total, so `start + load` and `generation` show `-`. The state lines show where the time went: most of it is the start, not the generation.

The stopped Endpoint still exists, and the run is over: nobody will start it again. So the notebook's `delete_endpoints()` deletes every Endpoint the run created, stopped or not. `agent_endpoints()` from `serverless.py` lists every `agent-...` Endpoint in your project, before and after.

## When the run breaks in the middle

There's a problem. Section 2 of the notebook, "When the run breaks in the middle", runs the agent again. About half a minute after `start_endpoint` is printed, stop the cell (**Kernel → Interrupt**). Then check, with the next cell or in a terminal:

```bash
nebius ai endpoint list
```

The `agent-sana-...` Endpoint is still there, and it's running. The agent never got to `stop_endpoint`, and the Endpoint will bill until someone stops or deletes it. A crash, a network error or a closed laptop does the same.

The instructions can't fix this: they only work while the agent runs. So we delete the GPUs in our code, whatever happens to the agent. The notebook's `run_agent()` runs the agent inside `try`/`finally`, and the `finally` block calls `delete_endpoints()`, which deletes every Endpoint in `endpoints`.

Why around the whole run, and not inside `start_endpoint`? PydanticAI runs a plain `def` tool in a separate thread. An interrupt stops the agent run, but not that thread, so a `try`/`finally` inside the tool would never run. The run is where the interrupt lands.

That works only if every Endpoint is in `endpoints`, including one whose model is still loading. So `start_endpoint` adds it as soon as `create()` returns its ID, before the long wait.

The rule: the agent may start and stop GPUs, and our code makes sure they're deleted.

Run `run_agent()` and interrupt it again: this time `agent_endpoints()` shows no `agent-...` Endpoint left.

## Why the video waits until 2.4

The ad also needs a video, and in 2.1 we had a Wan2.2 Endpoint for it. Why not let the agent create that one too?

Because every new Endpoint starts cold. Wan2.2's weights are about 126 GB, and they're downloaded every time a new GPU starts. In 1.5, one Wan2.2 Job on an H100 spent 158 s starting up and 1046 s loading the model, then 77 s per clip. So the agent would wait about 20 minutes before the first frame, for about a minute of generation: 94% of the time is the start `[calc]`. And it adds up: the agent would wait for Sana to start, make the image, then wait for Wan2.2 to start.

There are two ways around the wait:

- **Start Wan2.2 while the image is being made.** That hides part of the wait. But the video GPU bills while it sits idle during the image work, and it's wasted money if the keyframe turns out to be bad.
- **Make the video in a Job.** The start is the same, but a Job bills only while it works, and the agent doesn't have to sit inside one tool call for 20 minutes.

We take the second way, in 2.4. Making the start itself cheaper, by sharing it across many assets, is Module 3.

## Jobs: keyframe options in one Job

An Endpoint waits for requests, so someone has to delete it. A Job runs one piece of work and stops by itself, as in [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md). You pay only while it runs.

A Job pays the same start as a new Endpoint: a VM, the container image and the model load. So instead of one image per Job, the agent asks for several options at once. It writes up to four prompts for the same idea, one Job makes all of them, and the agent looks at them and picks one. Sana loads once for all of them. In 1.5, Sana took 90 s to load and less than a second per image at 512×512, so four options should cost not much more than one `[est]`.

The two GPUs suit different work:

- **An Endpoint** is for trying things one at a time: generate, look, regenerate, with seconds per image once it's ready.
- **A Job** is for deciding up front: pick the prompts, pay one start for all of them, and nothing sits idle.

The Job runs `job_gen.py` on the worker image from Module 1, `santa-worker`, which already has Sana, so we don't build a new image. For a list of prompts, `job_gen.py` loads Sana once and writes `image-0.png`, `image-1.png` and so on to `jobs/<name>/` in your bucket, with a `metrics.json` that has the model load time and the time of each image.

`ns.Job(...)` takes the same settings as `nebius ai job create` in 1.4. The tool `generate_keyframe_options(prompts)` writes them out:

- `image` and `command`: the worker image, running `python /job/job_gen.py /job/request.json`;
- `inject_files`: copies `job_gen.py` and a `request.json` with the prompts into the Job;
- `volumes`: mounts your bucket at `/data`, where `job_gen.py` writes the images;
- `gpu='h100'`, `pricing='spot'`: a preemptible H100 at the spot price, like in 1.4;
- `preemption_retries=1`: if Nebius takes the GPU back, `wait()` creates the Job once more;
- `timeout='1h'`: if anything hangs, the Job stops anyway.

Then the tool calls `create()`, `wait()` until the Job ends, and copies the images from the bucket with the AWS CLI. It returns their paths. Our code caps it at four prompts, and raises an error if the Job didn't complete. It also adds each Job to `jobs`, the list of every Job the run created. Section 3 gives the tool to a second agent, `job_agent`, together with `view_image`. Every call is a new Job, so its instructions allow two calls at most.

A Job ends by itself, but if the run breaks while a Job runs, nobody waits for its result. So `run_agent()` gets one more rule: when the run breaks, cancel the Jobs in `jobs` that haven't ended. Endpoints are still deleted in every case.

We cancel Jobs only when the run breaks, not every time it ends. In 2.4 the agent submits a video Job and returns without waiting for it, and that Job has to keep running.

Run section 3 of the notebook, "Jobs: keyframe options in one Job":

<!-- TODO live run: replace with the real output -->

```text
TOOL CALL (job_agent): generate_keyframe_options({"prompts": ["...", "...", "...", "..."]})
TOOL CALL (job_agent): view_image({"path": "out/jobs/images-2026.../image-0.png"})
TOOL CALL (job_agent): view_image({"path": "out/jobs/images-2026.../image-1.png"})
TOOL CALL (job_agent): view_image({"path": "out/jobs/images-2026.../image-2.png"})
TOOL CALL (job_agent): view_image({"path": "out/jobs/images-2026.../image-3.png"})
... s
```

It works, and nothing is left running afterwards. In `print_costs()`, the Job's line also splits its time. `generation` is how long Sana took to make all the images, from the Job's `metrics.json`. `start + load` is the rest: starting the VM, pulling the image and loading the model, paid once for all the options. In [1.5](../01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md) terms, `start + load` is the fixed cost F, and `generation` is c per image times the number of images. Compare the two: most of the Job is `start + load`.

## Common failures and recovery

| Symptom | Cause | Fix |
|---|---|---|
| `ValidationError: Project or region configuration is missing or ambiguous` from `create()` | There's no `nebius` CLI profile for the library to read | Set up the CLI profile as in Module 1, then run `nebius ai endpoint list` in a terminal to check it |
| `AccessError` from `create()` | Your sign-in expired, or your account can't create Endpoints or Jobs in this project | Run `nebius ai endpoint list` in a terminal: it shows the same problem. Sign in again, or ask for access |
| `RuntimeError: The sana endpoint is ERROR` | The Endpoint failed to start: no free GPU, or the container failed | Open the Endpoint's logs in the console. The `finally` block deletes it |
| `RuntimeError: The sana endpoint is STOPPED`, or a connection error from `generate_image` | Nebius took the spot GPU back (preempted), and the Endpoint stopped | Run again. If it keeps happening, use `pricing='on-demand'` in `start_endpoint`. The `finally` block deletes the stopped Endpoint |
| `WaitTimeout` from `start_endpoint` | The model didn't answer on `/v1/models` within 30 minutes | Check the Endpoint's logs in the console. The `finally` block deletes it |
| `SSLError: CERTIFICATE_VERIFY_FAILED` from `generate_image`, after `start_endpoint` said the Endpoint is ready | `REQUESTS_CA_BUNDLE` was set, for example by a company tool, to a CA bundle without the public roots. `requests` in `gen.py` uses it; the library's readiness check doesn't | Add an empty `REQUESTS_CA_BUNDLE=` to `.env` and run the setup cell again: `requests` then uses its default CAs. If your network needs that bundle, add the public roots to it instead |
| An `agent-...` Endpoint exists after the run ended | The tool runs in its own thread, and an interrupt during `create()` can finish creating it after `finally` ran. A kernel restart loses `endpoints` too | Run the notebook's "Clean up" cell: it deletes every `agent-...` Endpoint |
| `AssertionError: Set BUCKET in .env` | `BUCKET` is missing or empty | Set it to your bucket's name and run the setup cell again |
| `ValidationError` about volumes before the Job starts | `BUCKET` has more than the bucket's name, such as `s3://` | Set `BUCKET` to the name only |
| `AccessError: The bucket ... was not found in project ...` | `BUCKET` is misspelled, or the bucket is in another project | Check the name with `aws s3 ls` as in Module 1. Nothing was created |
| `RuntimeError: Job ... ended FAILED` | The script in the Job failed | Check `nebius ai job logs <job-id>` |
| `CalledProcessError` from `aws s3 cp` after a Job | The AWS CLI isn't set up for your bucket, or `BUCKET` is wrong | Set up the AWS CLI as in [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#set-up-the-cli-and-the-bucket) |
| The Job is stuck before it runs, then `ERROR` with `NotEnoughResources` | No free GPU | Try again later, or use `pricing='on-demand'` in `ns.Job(...)`, at the regular price |
| `RuntimeError: Job ... ended ERROR` after running a while | The spot GPU was taken back twice: the first time, `wait()` created the Job again | Run it again later |

## What bills

| Resource | Billed while |
|---|---|
| Endpoint | It's `RUNNING`, idle or not. Stopped: no compute, but mounted volumes still bill ([Stop and start](https://docs.nebius.com/serverless/maintenance/stop-start)). Nothing after you delete it |
| Job | Running; it stops by itself when the work is done, or at the 1-hour timeout. A Job created again after preemption bills again |
| Bucket | Stored data, all the time: the Job writes to `jobs/` |

Rates: [Nebius pricing](https://docs.nebius.com/compute/resources/pricing), [Object Storage pricing](https://docs.nebius.com/object-storage/resources/pricing).

The notebook's last cell, "Clean up", deletes every `agent-...` Endpoint, lists again and prints what's left, and cancels unfinished Jobs. Then check that nothing is `RUNNING`:

```bash
nebius ai endpoint list
nebius ai job list
```

## What's next

A keyframe Job takes minutes, and the agent waits inside one tool call for all of them. For a video, the Job takes about 20 minutes. In the next lesson, we make the video a Job that the agent starts and doesn't wait for.

> ⚠️ **Remove all running resources after the lesson to prevent bills.** Stop or delete every Endpoint, Job and DevLab you started, even after a failed run, and delete bucket data you no longer need. An Endpoint or DevLab keeps billing while it runs, even when idle.

## References

1. [`nebius-serverless`](https://mnrozhkov.github.io/nebius-serverless/) (library docs): `ns.Endpoint`, `ns.Job`, `wait()`, `stop()` and `start()`. Not an official Nebius product. Its [image agent example](https://github.com/mnrozhkov/nebius-serverless/tree/main/examples/agents/endpoints-image-agent) is this lesson's section 1 as a script.
2. [Serverless AI: stop and start](https://docs.nebius.com/serverless/maintenance/stop-start) (docs): what a stopped Endpoint keeps and what it bills.
3. [Serverless AI: jobs](https://docs.nebius.com/serverless/jobs/manage) (docs): create, check and cancel Jobs.
4. [Serverless AI: lifecycle](https://docs.nebius.com/serverless/lifecycle) (docs): the states an Endpoint and a Job go through.
5. [PydanticAI](https://pydantic.dev/docs/ai/) (framework docs): agents, tools, `ModelRetry` and event stream handlers.
6. [The `try` statement](https://docs.python.org/3/reference/compound_stmts.html#the-try-statement) (Python reference): when `finally` runs.

<!-- nav:start -->
[← Previous: 2.2 Creating the Media Agent](02-agent.md) · [Next: 2.4 Long-running Jobs as Tools →](04-long-running-tools.md)
<!-- nav:end -->
