"""The GPU code of lessons 2.4 and 2.5: keyframe options and one video, as nebius-serverless Tasks.

Nothing here runs on your laptop. The notebook passes these two functions to `ns.Task`, which
runs each one in a Nebius job on the Module 1 worker image
(docker.io/mnrozhkov/santa-worker:v0.1.0): it has Sana, Wan2.2, their libraries and the
Module 1 code in /app.

`ns.Task` sends each function as its source code, on its own. So each function is
self-contained: its imports are inside its body, and it uses no other name from this file.

Each function writes its files to $NS_OUTPUT_DIR, the run's folder in your bucket, and returns
a small JSON value: the file names, the model load time and the generation time of each file
(`load_s`, `latency_s`, as in Module 1's metrics), and small JPEG previews, as base64, for the
agent and the reviewer to look at without downloading the files.
"""


def generate_images(prompts: list[str], preview_px: int = 512) -> dict:
    """Make one image per prompt with Sana. Runs in the GPU job.

    Loads Sana once, then writes image-<i>.png to $NS_OUTPUT_DIR. Returns the file names,
    the model load time, each image's time, and a JPEG preview of each image, at most
    preview_px on a side.
    """
    import base64
    import io
    import os
    import sys
    import time

    sys.path.insert(0, "/app")  # the worker's code: common.py, models.py
    import torch

    from common import load_pipeline
    from models import SANA

    spec = SANA.with_overrides(width=1024, height=1024)
    out = os.environ["NS_OUTPUT_DIR"]
    start = time.monotonic()
    pipe = load_pipeline(spec)
    load_s = time.monotonic() - start
    print(f"Sana loaded in {load_s:.1f} s", flush=True)

    images, latency_s, previews = [], [], []
    for i, prompt in enumerate(prompts):
        start = time.monotonic()
        # A seed per image, so two similar prompts still give two different options
        generator = torch.Generator(device="cuda").manual_seed(spec.seed + i)
        image = pipe(prompt=prompt, **spec.params, generator=generator).images[0]
        latency_s.append(round(time.monotonic() - start, 2))
        name = f"image-{i}.png"
        image.save(os.path.join(out, name))  # a PNG can be written to the bucket mount directly
        preview = image.convert("RGB")
        preview.thumbnail((preview_px, preview_px))
        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG", quality=80)
        previews.append(base64.b64encode(buffer.getvalue()).decode())
        images.append(name)
        print(f"{name} in {latency_s[-1]:.1f} s", flush=True)
    return {
        "images": images,
        "load_s": round(load_s, 1),
        "latency_s": latency_s,
        "previews": previews,
    }


def generate_video(prompt: str, image_path: str, preview_px: int = 512) -> dict:
    """Make one video from a keyframe with Wan2.2. Runs in the GPU job.

    image_path is the keyframe as the job sees it: a file under /ns, such as image-0.png in
    the folder of an image run (`run.output_path`). Writes video.mp4 to $NS_OUTPUT_DIR.
    Returns the file name, the model load time, the generation time, and 4 frames as JPEG
    previews: the first, at one third, at two thirds and the last.
    """
    import base64
    import io
    import os
    import shutil
    import sys
    import tempfile
    import time

    sys.path.insert(0, "/app")  # the worker's code: models.py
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
    print(f"Wan2.2 loaded in {load_s:.1f} s", flush=True)

    start = time.monotonic()
    generator = torch.Generator(device="cuda").manual_seed(WAN_I2V.seed)
    frames = pipe(
        image=first_frame, prompt=prompt, **WAN_I2V.params, generator=generator
    ).frames[0]
    gen_s = time.monotonic() - start
    print(f"video in {gen_s:.1f} s", flush=True)

    # MP4 writers seek back into the file, which a bucket mount doesn't support:
    # write to local disk first, then copy the finished file (Module 1, lesson 04)
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, "video.mp4")
        export_to_video(frames, local, fps=WAN_I2V.fps)
        shutil.copyfile(local, os.path.join(os.environ["NS_OUTPUT_DIR"], "video.mp4"))

    # 4 frames for the review in 2.5, from the same frames as the video: no ffmpeg needed.
    # The pipeline returns them as floats in [0, 1], which export_to_video also converts this way
    previews = []
    n = len(frames)
    for i in (0, n // 3, 2 * n // 3, n - 1):
        frame = Image.fromarray((frames[i] * 255).astype("uint8"))
        frame.thumbnail((preview_px, preview_px))
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=80)
        previews.append(base64.b64encode(buffer.getvalue()).decode())
    return {
        "video": "video.mp4",
        "load_s": round(load_s, 1),
        "latency_s": [round(gen_s, 2)],
        "frames": previews,
    }
