---
video_url: ""
prev_url: 03-gpu-tools.md
next_url: 05-judge-loop.md
---

# 2.4 Long-running Jobs as Tools

In 2.3 a Job made one image and stopped by itself, but the agent waited for it. Now we move the video to a Job. A video Job runs for about 20 minutes, so the agent starts it and doesn't wait: our code waits instead, and gives the result back to the agent when the Job is done.

We continue in the same notebook as in 2.3.

## Why a video Job takes so long

In [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#watch-it), the Wan2.2 model took 1046 s to load in a Job, and then 77.7 s per clip on an H100. Loading is mostly downloading the weights, and every new Job does it again. So one video Job is about 20 minutes.

## The first attempt: a tool that waits

The obvious tool is the one from 2.3, with a video:

```python
def generate_video_job(prompt: str, image_path: str) -> str:
    """
    Animate an image into a 5-second video in a Serverless Job and return the path.
    The image becomes the first frame.
    """
    job_id = jobs.submit('video', prompt, image_path)
    jobs.wait(job_id)
    return jobs.download(job_id)
```

There's a problem. The agent calls this tool and stays inside it for 20 minutes. The cell runs all that time, and if the kernel restarts, the laptop goes to sleep or the connection drops, the agent run is gone. The Job isn't: it keeps running on its GPU and writes the video to the bucket. But the agent has lost track of it, and if we just run the agent again, it submits a second video and we pay twice.

## Submit now, check later

So we split the tool in two. One starts the Job and returns its ID right away:

```python
def submit_video_job(prompt: str, image_path: str) -> str:
    """
    Start a Serverless Job that animates the image into a 5-second video.
    The image becomes the first frame. Returns the Job ID right away:
    the video takes about 20 minutes. Don't wait for it.
    """
    return jobs.submit('video', prompt, image_path)
```

The other checks a Job and returns the video when it's done:

```python
def check_job(job_id: str) -> str:
    """
    Check a video Job. Returns its state, and the video path when it's done.
    """
    state = jobs.status(job_id)
    if state == 'COMPLETED':
        return f'COMPLETED: {jobs.download(job_id)}'
    return state
```

The video now runs as a Job, so the agent doesn't need the video Endpoint anymore. It still uses the image Endpoint from 2.3:

```python
media_instructions = """
You help user create a video advertisement based on the idea they give you.

GPUs cost money while they run. Start the image endpoint before you generate
an image, and stop it as soon as the image is good.

First generate an image and check it with view_image. If it doesn't contain
what you expect, regenerate it with a different prompt.

Then start the video with submit_video_job. It takes about 20 minutes.
Don't wait for it: tell the user the Job ID and finish.
When you get a message that the Job has finished, check it with check_job
and give the user the path to the video.
""".strip()

media_agent = Agent(
    model=model,
    tools=[
        start_endpoint,
        stop_endpoint,
        sana_generator.generate_image_tool,
        view_image,
        submit_video_job,
        check_job,
    ],
    instructions=media_instructions
)

result = await run_media_agent('a desk lamp, a person working from home, dusk')
print(result.output)
```

<!-- TODO live run: replace with the real output -->

```
TOOL CALL (media_agent): start_endpoint({"name": "image"})
TOOL CALL (media_agent): generate_image_tool({"prompt": "..."})
TOOL CALL (media_agent): view_image({"path": "..."})
TOOL CALL (media_agent): stop_endpoint({"name": "image"})
TOOL CALL (media_agent): submit_video_job({"prompt": "...", "image_path": "..."})

The keyframe is ready and the video is rendering: Job aijob-... It takes about 20 minutes.
```

The agent run ends in seconds. The Job runs on its own.

## Our code waits, not the agent

Now we wait for the Job in plain Python. `jobs.wait()` checks it every 30 seconds; no LLM call happens while we wait:

```python
job_id = list(jobs.jobs)[-1]
jobs.wait(job_id, poll_s=60)
```

When it returns, we tell the agent. `message_history` continues the same conversation, so the agent knows which Job and which ad we mean:

```python
result = await media_agent.run(
    f'Job {job_id} has finished.',
    message_history=result.all_messages(),
    event_stream_handler=callback,
)
print(result.output)
```

<!-- TODO live run: replace with the real output -->

```
TOOL CALL (media_agent): check_job({"job_id": "aijob-..."})

Your video is ready: out/jobs/video-2026.../video.mp4
```

## After a restart

Every time `jobs.submit()` starts a Job, it saves the Job ID and the Job's inputs to `jobs.json`. Let's use that. Submit a video with the agent, then restart the kernel (Kernel → Restart) before it finishes.

The conversation is gone with the kernel. The Job isn't. Run the setup cells again (the imports, `model`, the tools and `media_agent`), then:

```python
jobs = Jobs(os.getenv('BUCKET'), usd_per_hour=JOB_GPU_PRICE)

for job_id, job in jobs.jobs.items():
    print(job_id, job['kind'], jobs.status(job_id))
```

<!-- TODO live run: replace with the real output -->

```
aijob-... video RUNNING
```

The Job is still there, so we wait for it and check it, without submitting anything new:

```python
jobs.wait(job_id, poll_s=60)
check_job(job_id)
```

```bash
nebius ai job list
```

One video Job, one video.

## When a Job fails

A Job can end in two bad ways, and they need different answers:

- `FAILED`: our script exited with an error. A bad input or a bug. Running it again with the same input fails the same way.
- `ERROR`: the infrastructure failed. The preemptible VM was taken back, there was no free GPU, or the VM didn't start. Running it again can work.

Nebius doesn't restart either one for us here. Our Jobs use `--restart-policy never`, and even `on-failure` only reacts to the container's exit code: a preempted VM or a failed start ends in `ERROR` and is never restarted automatically ([Job auto-restarts](https://docs.nebius.com/serverless/jobs/auto-restarts)).

Let's see a `FAILED` Job. We send a file that isn't an image as the keyframe:

```python
bad_job = jobs.submit('video', 'test', 'jobs.json')
jobs.wait(bad_job)
```

```bash
nebius ai job logs <bad_job>
```

<!-- TODO live run: replace with the real output -->

```
... PIL.UnidentifiedImageError: cannot identify image file '/data/jobs/video-.../keyframe.png'
```

`job_gen.py` opens the keyframe before it loads the model, so this fails in a few minutes, not after the model load.

We give the agent the difference. `check_job` explains both states:

```python
def check_job(job_id: str) -> str:
    """
    Check a video Job. Returns its state, and the video path when it's done.
    """
    state = jobs.status(job_id)
    if state == 'COMPLETED':
        return f'COMPLETED: {jobs.download(job_id)}'
    if state == 'FAILED':
        return 'FAILED: the Job itself failed. Don\'t resubmit it: tell the user to read its logs.'
    if state == 'ERROR':
        return 'ERROR: the infrastructure failed, for example the GPU was preempted. You can resubmit it once.'
    return state
```

And a tool that resubmits a Job from the inputs saved in `jobs.json`, only after `ERROR` and only once per video:

```python
def resubmit_job(job_id: str) -> str:
    """
    Resubmit a video Job that ended in ERROR. Returns the new Job ID.
    """
    job = jobs.jobs[job_id]
    if job['state'] != 'ERROR':
        return f'Not resubmitted: the Job is {job["state"]}. Only ERROR can be resubmitted.'
    if job.get('resubmitted_as') or job.get('resubmit_of'):
        return 'Not resubmitted: this video was already resubmitted once.'

    new_job_id = jobs.submit(job['kind'], job['prompt'], job['image_path'])
    job['resubmitted_as'] = new_job_id
    jobs.jobs[new_job_id]['resubmit_of'] = job_id
    jobs.save()
    return new_job_id
```

Note that this is a resubmit, not a resume. A video has no partial result to keep: if the GPU is taken away halfway, the new Job starts from the beginning, and costs the same as the first. Resuming pays off when one Job makes many assets and can skip the finished ones. That's Module 3.

If you don't want to deal with preemption for a single video, run it on a regular VM: `Jobs(..., preemptible=False)` creates Jobs with `--on-demand`, at the regular price ([1.4: Pick the price](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#pick-the-price)).

Finally, a tool to stop a Job we don't need anymore, for example when the user changes their mind:

```python
def cancel_job(job_id: str) -> str:
    """
    Cancel a video Job that is no longer needed.
    """
    return jobs.cancel(job_id)
```

Add `resubmit_job` and `cancel_job` to the agent's tools:

```python
media_agent = Agent(
    model=model,
    tools=[
        start_endpoint,
        stop_endpoint,
        sana_generator.generate_image_tool,
        view_image,
        submit_video_job,
        check_job,
        resubmit_job,
        cancel_job,
    ],
    instructions=media_instructions
)
```

Whatever the agent does, `--timeout 1h` stops every Job that runs too long.

The agent now spends 20 minutes of GPU time on a video from whatever image it liked. In the next lesson, a separate reviewer checks the image before any video is made.

## Go further

- [PydanticAI deferred tools](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/): the framework's own way to end a run while a tool call is pending and continue it later.
- The Wan2.2 Endpoint also has an asynchronous Videos API (`POST /v1/videos`, then poll), the same idea on an Endpoint ([vLLM-Omni Videos API](https://docs.vllm.ai/projects/vllm-omni/en/stable/serving/videos_api/)).
- [PydanticAI durable execution](https://pydantic.dev/docs/ai/durable-execution/overview/): engines that save every step of an agent run, so a crashed run continues where it stopped.

<!-- nav:start -->
[← Previous: 2.3 Starting and Stopping GPUs from the Agent](03-gpu-tools.md) · [Next: 2.5 Reviewing Images Before the Video →](05-judge-loop.md)
<!-- nav:end -->
