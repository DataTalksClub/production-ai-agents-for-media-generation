<p align="center">
  <img src="../images/module-2-cover.png" alt="Module 2, Make it intelligent: Multi-Agent Media Workflows. The agent loop, GPU models as typed tools over MCP, long-running tools, planner, generator and reviewer. You ship Homework 2: Media Agent" width="100%">
</p>

# Module 2: Multi-Agent Media Workflows

Welcome to Module 2 of Production AI Agents for Generative Media! This week we make it intelligent: give an agent GPU workloads as tools, let it start and stop the GPUs it needs, run the long video as a Job, and add a reviewer that sends a keyframe back for regeneration instead of accepting the first output.

> [!NOTE]
> This module builds on Module 1: the Endpoints, Jobs, Object Storage bucket and cost terms from [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md) and [1.5](../01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md). The agent's LLM runs on [Nebius Token Factory](https://docs.tokenfactory.nebius.com/quickstart), an OpenAI-compatible API.

> [!WARNING]
> Make sure you stop or delete your resources (Endpoints, Jobs) when you finish the module to avoid charges. An Endpoint bills while it's RUNNING, even when the agent isn't calling it. Video is the most expensive asset: keep the fast path to two videos or fewer.

* Video Link (Coming Soon)
* Slides (Coming Soon)

<p align="center">
  <img src="../images/diagram-agent-gpu-tools.png" alt="A CPU agent with planner, generator and reviewer calls GPU models as typed tools: image, voice, video and speech to text. Those tools run on Serverless AI Endpoints and Jobs, and results go to object storage" width="100%">
</p>

## What you will learn

By the end of this module, you will be able to:

* Build a media agent with [PydanticAI](https://pydantic.dev/docs/ai/) that uses image and video models on Serverless AI as tools, and see every tool call it makes
* Let the agent start GPU Endpoints with the models it needs and stop them when it's done, and make sure your code deletes them even when the agent run breaks
* Run long generations as Serverless Jobs the agent submits and doesn't wait for, find them again after a restart, and resubmit a Job only when the infrastructure failed
* Add a separate reviewer agent with a typed verdict, check every keyframe against the brief before paying for the video, and review the finished video from its frames
* Add up what one ad cost with the Module 1 cost terms, and see which part of it is fixed

Default path for the whole module:

- one [PydanticAI](https://pydantic.dev/docs/ai/) agent on [Nebius Token Factory](https://docs.tokenfactory.nebius.com/quickstart)
- the [Sana](https://github.com/nebius/serverless-ai-cookbook/blob/main/templates/endpoint-sana/README.md) Endpoint for images
- [Wan2.2-I2V-A14B](https://github.com/nebius/serverless-ai-cookbook/blob/main/templates/endpoint-wan22-i2v-a14b/README.md) for video: on an Endpoint in 2.1–2.2, as a Job from 2.4

2.1 and 2.2 continue in one Jupyter notebook. 2.3 has its own notebook, [`code/03-gpu-tools.ipynb`](code/03-gpu-tools.ipynb), which repeats the 2.1–2.2 setup so it runs on its own.

## Lessons

* [2.1 Environment Preparation](01-environment-preparation.md) - Set up the Sana and Wan2.2 Endpoints and generate a keyframe image and a video from it with `gen.py`.
* [2.2 Creating the Media Agent](02-agent.md) - Give a PydanticAI agent the image and video tools, print its tool calls, and let it look at the image before it makes the video.
* [2.3 Starting and Stopping GPUs from the Agent](03-gpu-tools.md) - Give the agent tools to start a Sana Endpoint and stop it when it's done, delete it in code when a run breaks, and let the agent pick a keyframe from options made in one Job.
* [2.4 Long-running Jobs as Tools](04-long-running-tools.md) - Run the video as a Job the agent submits and doesn't wait for, find it again after a restart, and tell a failed Job from a preempted one.
* [2.5 Reviewing Images Before the Video](05-judge-loop.md) - Add a reviewer agent that checks every keyframe before the 20-minute video Job, review the finished video from its frames, and add up what the ad cost.

## Homework 2: Media Agent

Build a media agent for a short coffee ad video: plan → keyframe → judge → regenerate → video, with a full trace of every step.

* The agent judges the keyframe and regenerates on `RETRY` instead of accepting the first output. Show recovery on a fixture keyframe; your live run may pass on the first attempt.
* Video runs as a long-running tool with a ticket
* Tools called directly or over MCP, your choice
* Report the cost per video, split by step, and whether you chose an agent, a workflow or a hybrid for this brief, and why

Questions and submission: [homework.md](../cohorts/2026/homework/02-multi-agent-media-workflows/homework.md).

## Module structure

One page per lesson at the module root. The code you download in the lessons is in `code/`.

```text
02-multi-agent-media-workflows/
├── README.md
├── 01-environment-preparation.md
├── 02-agent.md
├── 03-gpu-tools.md
├── 04-long-running-tools.md
├── 05-judge-loop.md
├── assets/
│   └── no-person.png       # 2.5: the 2.2 keyframe without a person, for the reviewer
└── code/
    ├── .env.example        # what goes into your .env
    ├── gen.py              # 2.1: ImageGenerator and VideoGenerator for the Sana and Wan2.2 Endpoints
    ├── 03-gpu-tools.ipynb  # 2.3: the lesson's notebook
    ├── agent_utils.py      # 2.3: view_image and NamedCallback from 2.2, to import
    ├── serverless.py       # 2.3: find leftover Endpoints, record costs; 2.4: submit and check Jobs
    └── job_gen.py          # 2.3: the script a Job runs to make images or one video
```

## Setup

Do this once, before the module.

1. **Module 1 setup:** a Nebius account with credits, the [Nebius CLI](https://docs.nebius.com/cli/install), an Object Storage bucket and the AWS CLI configured for it. See [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#set-up-the-cli-and-the-bucket). You need the CLI and the bucket from 2.3 on.
2. **A Token Factory API key** from [Nebius Token Factory](https://docs.tokenfactory.nebius.com/quickstart), for 2.2.
3. **`ffmpeg`** on your laptop, for the video review in 2.5.

Lesson 2.1 creates the project with `uv init` and downloads `gen.py`. 2.3 adds [`nebius-serverless`](https://mnrozhkov.github.io/nebius-serverless/) with `uv add` and downloads `serverless.py`, `job_gen.py`, `agent_utils.py` and its notebook next to it. Your `.env` grows lesson by lesson; [`code/.env.example`](code/.env.example) shows all of it.

From 2.3 on, the agent creates the Endpoints and your code deletes them. Still check at the end of every session that nothing is `RUNNING`:

```bash
nebius ai endpoint list
nebius ai job list
```

# Community Notes

Did you take notes? You can share them here:

* Add your notes here!
