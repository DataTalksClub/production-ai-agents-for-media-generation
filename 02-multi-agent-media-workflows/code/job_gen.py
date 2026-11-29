"""Images or one video as a Nebius Job, for lessons 2.3 and 2.4.

serverless.py injects this file and a request into the Module 1 worker image
(docker.io/mnrozhkov/santa-worker:v0.1.0). That image already has Sana, Wan2.2 and their
libraries, with the Module 1 code in /app, so the Job needs no image of its own.

The request is a small JSON file:

    {"kind": "image", "prompt": "...", "out": "/data/jobs/<name>"}
    {"kind": "images", "prompts": ["...", "..."], "out": "/data/jobs/<name>"}
    {"kind": "video", "prompt": "...", "image": "/data/jobs/<name>/keyframe.png", "out": "/data/jobs/<name>"}

/data is your bucket. The Job writes image.png, image-0.png ... image-<N-1>.png or video.mp4 there,
plus metrics.json with the model load time and the generation time of each file (`load_s`,
`latency_s`, as in Module 1's metrics_batch.json). "images" loads Sana once for all prompts.
"""

import json
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/app")  # the worker's own code: common.py, models.py


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)  # shows up in `nebius ai job logs`


def make_images(prompts: list[str], filenames: list[str], out: Path) -> tuple[float, list[float]]:
    """Load Sana once, then make one image per prompt. Returns the load time and each image's time."""
    import torch
    from common import load_pipeline
    from models import SANA

    spec = SANA.with_overrides(width=1024, height=1024)

    start = time.monotonic()
    pipe = load_pipeline(spec)
    load_s = time.monotonic() - start
    log(f"image model loaded in {load_s:.1f} s")

    gen_s = []
    for i, (prompt, filename) in enumerate(zip(prompts, filenames)):
        start = time.monotonic()
        # a different seed per image, so two similar prompts still give two different options
        generator = torch.Generator(device="cuda").manual_seed(spec.seed + i)
        image = pipe(prompt=prompt, **spec.params, generator=generator).images[0]
        gen_s.append(time.monotonic() - start)
        image.save(out / filename)  # a PNG can be written to the bucket mount directly
        log(f"{filename} in {gen_s[-1]:.1f} s")
    return load_s, gen_s


def make_video(prompt: str, image_path: Path, out: Path) -> tuple[float, float]:
    from PIL import Image, ImageOps

    # Read the keyframe before loading the model: a missing file fails in seconds, not after the load
    with Image.open(image_path) as still:
        from models import WAN_I2V

        first_frame = ImageOps.fit(still.convert("RGB"), WAN_I2V.size)

    import torch
    from diffusers import WanImageToVideoPipeline
    from diffusers.utils import export_to_video

    start = time.monotonic()
    pipe = WanImageToVideoPipeline.from_pretrained(WAN_I2V.model, torch_dtype=torch.bfloat16)
    pipe = pipe.to("cuda")
    load_s = time.monotonic() - start
    log(f"video model loaded in {load_s:.1f} s")

    start = time.monotonic()
    generator = torch.Generator(device="cuda").manual_seed(WAN_I2V.seed)
    frames = pipe(
        image=first_frame, prompt=prompt, **WAN_I2V.params, generator=generator
    ).frames[0]
    gen_s = time.monotonic() - start

    # MP4 writers seek back into the file, which a bucket mount doesn't support:
    # write to local disk first, then copy the finished file (Module 1, lesson 04)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "video.mp4"
        export_to_video(frames, str(local), fps=WAN_I2V.fps)
        shutil.copyfile(local, out / "video.mp4")
    return load_s, gen_s


def main(request_path: str) -> None:
    request = json.loads(Path(request_path).read_text())
    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)

    started_at = now()
    log(f"{request['kind']}: {str(request.get('prompt') or request.get('prompts'))[:80]}")
    if request["kind"] == "image":
        load_s, gen_s = make_images([request["prompt"]], ["image.png"], out)
    elif request["kind"] == "images":
        prompts = request["prompts"]
        load_s, gen_s = make_images(prompts, [f"image-{i}.png" for i in range(len(prompts))], out)
    elif request["kind"] == "video":
        load_s, video_s = make_video(request["prompt"], Path(request["image"]), out)
        gen_s = [video_s]
    else:
        raise ValueError(f"unknown kind: {request['kind']}")
    log(f"generated in {sum(gen_s):.1f} s")

    metrics = {
        "kind": request["kind"],
        "started_at": started_at,
        "finished_at": now(),
        "load_s": round(load_s, 1),
        "latency_s": [round(s, 1) for s in gen_s],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"finished: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
