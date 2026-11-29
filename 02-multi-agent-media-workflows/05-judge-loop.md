---
video_url: ""
prev_url: 04-long-running-tools.md
next_url: ../03-batch-media-generation-at-scale/01-batch-jobs.md
---

# 2.5 Reviewing Images Before the Video

A keyframe takes seconds on a running Sana Endpoint. A video Job takes about 20 minutes. So the cheap place to catch a bad result is the image: in this lesson a separate reviewer agent checks every keyframe against the brief, the agent regenerates it until it passes, and only then starts the video. At the end, the reviewer looks at the video too, and we add up what the ad cost.

We continue in the same notebook as in 2.4.

## Why a separate reviewer

In 2.2 the agent checked its own image with `view_image`. That's the same model that wrote the prompt, grading its own work. And the image from that lesson showed a desk lamp, a window and a laptop, but no person. Without a check, that image would now go into a 20-minute video Job.

So we give the check to a second agent, with its own instructions and one job: compare the image with the brief.

## The brief and the review

First, the brief. It says what must be in the ad and what must not:

```python
brief = """
Idea: a desk lamp, a person working from home, dusk
Must show: the desk lamp, the person, the desk
Must not show: real brand names, logos, readable text
""".strip()
```

The reviewer doesn't answer in free text. It returns a `Review`: a verdict our code can act on, the problems it found, and a fix for the prompt:

```python
from pydantic import BaseModel

class Review(BaseModel):
    verdict: Literal['PASS', 'RETRY']
    problems: list[str]
    fix: str
```

Now the reviewer. Same model, its own instructions, and `output_type=Review`:

```python
reviewer = Agent(
    model=model,
    name='reviewer',
    output_type=Review,
    instructions=f"""
You review images for a video ad. Compare the image with the brief:

{brief}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip(),
)
```

## Try it on a bad image

We saved the image from 2.2 without a person: [`assets/no-person.png`](assets/no-person.png).

```bash
wget https://raw.githubusercontent.com/DataTalksClub/production-ai-agents-for-media-generation/main/02-multi-agent-media-workflows/assets/no-person.png
```

<!-- TODO: add assets/no-person.png, the 2.2 image without a person (qwen_20261126-184847_ezg.png) -->

```python
review_result = await reviewer.run([
    'Review this image.',
    BinaryContent(data=Path('no-person.png').read_bytes(), media_type='image/png'),
])
review_result.output
```

<!-- TODO live run: replace with the real output -->

```
Review(verdict='RETRY', problems=['No person is visible in the image'], fix='Add "a person sitting at the desk, working on a laptop" to the prompt')
```

The reviewer saw what the agent missed. Try it on an image you like too: it should say `PASS`. A reviewer that says `RETRY` to everything would also pass the first test.

## The reviewer as a tool

The media agent calls the reviewer through a tool, like any other tool. An agent that calls another agent from a tool is the [agent delegation](https://pydantic.dev/docs/ai/guides/multi-agent-applications/) pattern in PydanticAI. We pass `usage=ctx.usage`, so the reviewer's tokens are counted in the media agent's run:

```python
from pydantic_ai import RunContext

reviews = []  # (image path, review), in order

async def review_image(ctx: RunContext[None], path: str) -> Review:
    """
    Check an image against the brief before making a video from it.
    Returns PASS, or RETRY with the problems and a fix for the prompt.
    """
    result = await reviewer.run(
        [
            'Review this image.',
            BinaryContent(data=Path(path).read_bytes(), media_type='image/png'),
        ],
        usage=ctx.usage,
    )
    reviews.append((path, result.output))
    return result.output
```

There's a problem: nothing stops the agent from regenerating forever, or from skipping the review and submitting the video anyway. We could ask for that in the instructions, but the video is the expensive step, so we enforce it in code.

First, a cap on attempts. `review_image` counts the reviews and stops after three:

```python
MAX_ATTEMPTS = 3

async def review_image(ctx: RunContext[None], path: str) -> Review | str:
    """
    Check an image against the brief before making a video from it.
    Returns PASS, or RETRY with the problems and a fix for the prompt.
    """
    if len(reviews) >= MAX_ATTEMPTS:
        return 'Stop: no attempts left. Tell the user the image did not pass the review.'

    result = await reviewer.run(
        [
            'Review this image.',
            BinaryContent(data=Path(path).read_bytes(), media_type='image/png'),
        ],
        usage=ctx.usage,
    )
    reviews.append((path, result.output))
    return result.output
```

Second, the video tool only accepts an image that just passed the review, and makes one video per run:

```python
MAX_VIDEOS = 1
videos = []

def submit_video_job(prompt: str, image_path: str) -> str:
    """
    Start a Serverless Job that animates the image into a 5-second video.
    The image must have passed review_image. Returns the Job ID right away:
    the video takes about 20 minutes. Don't wait for it.
    """
    if not reviews:
        return 'Not submitted: review the image first.'
    last_path, last_review = reviews[-1]
    if last_path != image_path or last_review.verdict != 'PASS':
        return 'Not submitted: this image has not passed review_image.'
    if len(videos) >= MAX_VIDEOS:
        return 'Not submitted: one video per run. Ask the user before making another one.'

    job_id = jobs.submit('video', prompt, image_path)
    videos.append(job_id)
    return job_id
```

The instructions now describe the loop. The order matters: all the reviewing happens on images, the image Endpoint stops, and only then the video starts:

```python
media_instructions = """
You help user create a video advertisement based on the idea they give you.

1. Start the image endpoint.
2. Generate an image and check it with review_image.
   On RETRY, generate a new image with the fix and review it again.
3. When an image gets PASS, stop the image endpoint.
4. Start the video with submit_video_job, using the image that passed.
   It takes about 20 minutes. Don't wait: tell the user the Job ID and finish.

When you get a message that the Job has finished, check it with check_job.
""".strip()

media_agent = Agent(
    model=model,
    tools=[
        start_endpoint,
        stop_endpoint,
        sana_generator.generate_image_tool,
        review_image,
        submit_video_job,
        check_job,
        resubmit_job,
        cancel_job,
    ],
    instructions=media_instructions
)
```

## The full run

To see the loop recover, we start from the bad image: we ask the agent to review `no-person.png` first, as if it were its first attempt.

```python
reviews.clear()
videos.clear()

result = await run_media_agent(
    f'{brief}\n\nI already have a first image: no-person.png. Review it first.'
)
print(result.output)
```

<!-- TODO live run: replace with the real output -->

```
TOOL CALL (media_agent): start_endpoint({"name": "image"})
TOOL CALL (media_agent): review_image({"path": "no-person.png"})
TOOL CALL (media_agent): generate_image_tool({"prompt": "... a person sitting at the desk ..."})
TOOL CALL (media_agent): review_image({"path": "out/quickstart/qwen_....png"})
TOOL CALL (media_agent): stop_endpoint({"name": "image"})
TOOL CALL (media_agent): submit_video_job({"prompt": "...", "image_path": "out/quickstart/qwen_....png"})
```

```python
for path, review in reviews:
    print(path, review.verdict, review.problems)
```

The first image got `RETRY`, the agent fixed the prompt, the second one got `PASS`, and only then did a video Job start. The image loop took about a minute. The video Job takes about 20:

```python
first_result = result
job_id = videos[-1]
jobs.wait(job_id, poll_s=60)

result = await media_agent.run(
    f'Job {job_id} has finished.',
    message_history=first_result.all_messages(),
    event_stream_handler=callback,
)
print(result.output)
```

## Reviewing the video

The keyframe passed, but the video can still go wrong: nothing moves, the person changes shape, or text appears halfway through. So the reviewer looks at the video too.

Our model can't take a video as input: PydanticAI lists video as unsupported for `OpenAIChatModel`, the class we use for Token Factory ([PydanticAI: input](https://pydantic.dev/docs/ai/core-concepts/input/)). It can take images, so we send it frames: the first, at one third, at two thirds and the last. We cut them with `ffmpeg`:

```python
import subprocess

def video_frames(path: str, count: int = 4) -> list[bytes]:
    duration = float(subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
        capture_output=True, text=True, check=True,
    ).stdout)

    frames = []
    for i in range(count):
        t = duration * 0.98 * i / (count - 1)  # 0.98: the very last moment may have no frame
        png = subprocess.run(
            ['ffmpeg', '-v', 'error', '-ss', str(t), '-i', path,
             '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'],
            capture_output=True, check=True,
        ).stdout
        frames.append(png)
    return frames
```

The video reviewer has its own checklist, for things that only show up over time:

```python
video_reviewer = Agent(
    model=model,
    name='video_reviewer',
    output_type=Review,
    instructions=f"""
You review a short video ad from 4 frames in time order: the start,
one third, two thirds and the end. The brief:

{brief}

PASS only if:
- something happens between the first and the last frame: the scene isn't frozen
- everything in "Must show" stays in frame and keeps its shape
- nothing from "Must not show" appears in any frame

Otherwise RETRY and list the problems.
""".strip(),
)
```

We run it from our code, not as a tool of the media agent. A `RETRY` on the video shouldn't send the agent back to work: another video is another 20 minutes, so a person decides.

```python
video_path = jobs.download(job_id)
frames = [BinaryContent(data=png, media_type='image/png') for png in video_frames(video_path)]

video_result = await video_reviewer.run(['Review this video.', *frames])
video_result.output
```

<!-- TODO live run: replace with the real output -->

```
Review(verdict='PASS', problems=[], fix='')
```

To check that it can say `RETRY`, give it a video where nothing moves: the first frame four times.

```python
frozen = [frames[0]] * 4
(await video_reviewer.run(['Review this video.', *frozen])).output
```

Four frames don't show everything: flicker, jerky motion or a glitch between two frames slip through. So watch the video once yourself. Evaluating videos properly is part of Module 4.

## What the ad cost

`serverless.py` recorded every GPU use, the same way as in [1.5](../01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md): price per hour × seconds. For the video Job, it also splits the time into `start + load`, the startup and model load, and `generation`:

```python
print_costs()
```

The LLM calls are paid per token. `result.usage()` counts the media agent and the image reviewer, because we passed `usage=ctx.usage`. The video reviewer ran on its own, so we add its run too. Take the prices for your model from the [Token Factory pricing](https://nebius.com/prices-ai-studio):

```python
LLM_PRICE_IN = ...   # USD per 1M input tokens
LLM_PRICE_OUT = ...  # USD per 1M output tokens

runs = [first_result, result, video_result]
input_tokens = sum(r.usage().input_tokens for r in runs)
output_tokens = sum(r.usage().output_tokens for r in runs)
llm_usd = (input_tokens * LLM_PRICE_IN + output_tokens * LLM_PRICE_OUT) / 1_000_000
print(f'LLM: {input_tokens} in, {output_tokens} out, ${llm_usd:.3f}')
```

<!-- TODO live run: replace with the real output and the numbers below -->

```
GPU use                 running, s  start + load, s  generation, s      USD
sana endpoint                  ...                -              -      ...
video job ......               ...              ...            ...      ...
total                                                                   ...
```

Look at the video Job. Most of its time is `start + load`: starting the VM and downloading 126 GB of weights. The generation itself is a minute or so. With the [1.5](../01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md) numbers (158 s startup, 1046 s load, 77 s per clip, H100 at $2.07 per hour spot), one video Job is about $0.74, and $0.69 of it is the fixed cost F. The same Wan 2.2 clip costs $0.20 from fal (1.5).

So a Job per video is the most expensive way to make one video. That's fine for one ad. For many, the fixed part has to be shared: one Job that makes many videos, or an Endpoint that stays warm while there's work. That's Module 3.

And the reviewer: each `RETRY` on an image cost a few seconds of the image Endpoint and one LLM call. Each bad video it prevented would have cost a whole Job.

<!-- nav:start -->
[← Previous: 2.4 Long-running Jobs as Tools](04-long-running-tools.md) · [Next: 3.1 Batch Generation with Serverless Jobs →](../03-batch-media-generation-at-scale/01-batch-jobs.md)
<!-- nav:end -->
