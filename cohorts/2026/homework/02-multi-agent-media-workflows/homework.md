## Homework 2: Media Agent

> [!NOTE]
> You need your Homework 1 idea and model, and lessons [2.1](../../../../02-multi-agent-media-workflows/01-environment-preparation.md) to [2.4](../../../../02-multi-agent-media-workflows/04-judge-loop.md). See [Module 2](../../../../02-multi-agent-media-workflows/README.md).
> Stop or delete every Endpoint and Job when you're done. A forgotten Endpoint bills while it's `RUNNING`.

In this homework, you turn your Homework 1 generator into an agent, step by step: first a GPU tool, then a judge you test on assets you labelled yourself, then a run of 5 assets where the judge decides what you keep.

Every step ends with a question. You answer it with a number or a line from your own run.

> Your numbers will differ from everyone else's: the idea, the model and the GPU are yours. Any honest answer counts.

## Setup

Use the same creative idea and the same model as in [Homework 1](../01-consistent-media-generation-on-serverless-gpus/homework.md). If you skipped it, pick an idea from its list and a model from the [Serverless AI Cookbook templates](https://github.com/nebius/serverless-ai-cookbook/blob/main/templates/README.md).

Start from your project folder from 2.1 to 2.4: `gen.py`, `agent_utils.py`, `gpu_utils.py` and your `.env`. For the agent, use PydanticAI with Nebius Token Factory as in [2.2](../../../../02-multi-agent-media-workflows/02-agent.md), or any other framework and LLM provider.

Sana images are the cheapest path: the tools from 2.3 work as they are. With video, judge the keyframe or a few frames, and make 3 assets in Question 7 instead of 5.

## Question 1. A GPU tool

Give your agent your Homework 1 model as a tool, as in [2.3](../../../../02-multi-agent-media-workflows/03-gpu-tools.md). Pick one:

* **A Serverless Endpoint** the agent starts and stops: `start_endpoint`, a generation tool, `stop_endpoint`
* **A Serverless Job** that takes the prompts, generates the assets and stops by itself

Your code sets the image, the GPU, spot or on-demand and the token. The agent only sends prompts. Put the cleanup in `finally` around the run, so the Endpoint is stopped or the Job cancelled even when the run breaks.

Which GPU tools did your agent use?

- Serverless Endpoint
- Serverless Job
- Both

## Question 2. The media

What media does your agent generate? Name the kind of media and the model, for example "images with Sana".

## Question 3. One asset, one trace

Run the agent on your idea for **one asset**, with `NamedCallback` from 2.2 printing every tool call:

```python
callback = NamedCallback(media_agent)

try:
    result = await media_agent.run("<your idea>", event_stream_handler=callback)
finally:
    stop_endpoints()  # or cancel the Job: your cleanup from 2.3
```

Count the `TOOL CALL` lines.

How many tool calls did the agent make for one asset, and in what order? Format: `N: tool, tool, ...`, for example `3: start_endpoint, generate_image, stop_endpoint`.

## Question 4. Where the time goes

Time the same one-asset run. Take the time around the whole run, from the first tool call until the GPU is stopped, and the time inside the generation call:

```python
import time

t0 = time.perf_counter()
# ... the run from Question 3, with its cleanup
total_s = time.perf_counter() - t0
```

For an Endpoint, time the request in your generation tool the same way. For a Job, read the generation time from what the Job script records, as `metrics.json` does in 2.3.

How long did the run take, and how much of it was generation? Format: `total s, generation s`, for example `261, 2`.

## Question 5. A brief the judge can check

Write a brief for your idea the way [2.4](../../../../02-multi-agent-media-workflows/04-judge-loop.md) does: what the asset **must show** and what it **must not show**. At least 3 items in total. Each one is something a model can check from the asset itself: "a person at the desk" works, "cozy" doesn't.

What criteria does your judge check? List them.

## Question 6. Test the judge before you trust it

Build the judge: a separate agent with its own instructions, your brief in them, and a typed answer, as in 2.4:

```python
class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str
```

The judge sees the asset in a form a model can read: an image, a few frames of a video, or text about an audio asset, such as a transcript of speech.

Now make a small test set, **at least 4 assets**:

* at least 2 that meet your brief
* at least 2 that break it. Generate them on purpose: ask for something from your "must not show" list, or leave out something from "must show"

You can reuse your Homework 1 assets. Look at each asset yourself and write down your verdict, `PASS` or `RETRY`, before the judge sees it. Then run the judge on each asset once and compare.

A **false acceptance** is a `PASS` from the judge on an asset you labelled `RETRY`.

How many assets did your judge get right, and how many false acceptances did it make? Format: `right/total, false acceptances`, for example `3/4, 1`.

If the judge makes a false acceptance, fix the brief or the judge's instructions and test again before you go on. Report the first result.

## Question 7. The run: 5 assets with the judge

Put the judge between generation and what you keep:

* The agent turns your idea into prompts and generates **5 assets** with the GPU tool: 5 variations of your idea
* The judge checks each asset once. On `RETRY`, the agent generates that asset again with the judge's fix
* At most **2 retries per asset**, 3 generations in all. Your code counts them, not the prompt: after the limit, the tool refuses and the asset is dropped
* You keep only assets with a `PASS`

Keep a record per asset in your code, not in the agent's answer: how many times it was generated and every verdict.

```python
@dataclass
class Asset:
    generations: int = 0
    verdicts: list[str] = field(default_factory=list)  # for example ["RETRY", "PASS"]
```

Start the GPU once for the whole run, not once per asset: every start pays the model load again.

How many generations did the run make in total? Between 5 and 15.

## Question 8. Pass rate

From the same records.

How many of the 5 assets passed on the first generation, and how many passed in the end? Format: `first, final`, for example `3, 5`.

## Question 9. Cost per accepted asset

Take the GPU time the run in Question 7 was billed for: from create to stop for an Endpoint, or the run time of the Job. Use the price per hour your run paid, as in Homework 1. See [Nebius prices](https://nebius.com/prices).

```text
run cost = GPU seconds / 3600 × price per hour
cost per accepted asset = run cost / assets that passed in the end
```

Leave out the LLM tokens.

What was your cost per accepted asset, in USD? If no asset passed, enter `n/a`.

## Check that nothing is running

```bash
nebius ai endpoint list
nebius ai job list
```

No Endpoint is `RUNNING` and no Job is unfinished. Delete what's left.

## Learning in Public

Share your assets and one thing your judge caught, or missed, in a short post. Tag DataTalksClub and Nebius, and submit the post link with your homework. Don't share credentials, Endpoint tokens or bucket keys.

See the [learning in public guide](https://datatalks.club/docs/courses/zoomcamp-logistics/learning-in-public/) for more ideas.

### Example post for LinkedIn

```text
Completed Module 2 of Production AI Agents for Generative Media!

I turned my Homework 1 generator into an agent: it generates <media> on a serverless GPU,
and a separate judge checks each asset against <N> criteria before I keep it.

My run: 5 assets, <G> generations, <F> passed on the first try, <P> in the end.
One accepted asset cost $<X>.
On my test set the judge got <R> of <T> right.

What surprised me: <one thing the judge caught, or missed>.

My code: <LINK>

@DataTalksClub @Nebius
```

## Submit the results

* Submit your results here: https://courses.datatalks.club/production-ai-agents-generative-media/homework/module2
* Add the link to your code: the agent, the judge and the test set with your labels
* All questions are about your own run. Any honest answer counts.
