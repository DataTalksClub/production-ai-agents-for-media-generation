import argparse
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

STARTED_AT = datetime.now(timezone.utc)

import torch
import diffusers
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

MODEL = 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers'
PARAMS = dict(height=480, width=832, num_frames=81, num_inference_steps=30, guidance_scale=5.0)
FPS = 16
SEED = 42
PRODUCT = (
    'Photorealistic commercial film of a new premium 250g specialty coffee bean pouch, '
    'matte terracotta paper, flat bottom, ivory label with an abstract black emblem, '
    'no readable text. The pouch remains unchanged throughout one continuous shot. '
)
SCENES = [
    'Slow camera push-in on a dark stone pedestal, soft rim light.',
    'Slow orbit around the pouch on warm oak, morning window light.',
    'Macro camera slide past roasted coffee beans towards the pouch.',
    'Slow dolly across a concrete plinth, dramatic studio side lighting.',
    'Gentle push-in with coffee cherries beside the pouch, natural daylight.',
    'Slow lateral camera move, ivory studio backdrop, soft shadows.',
    'Close-up tracking shot along the paper texture and folded top.',
    'Slow pull-back, ceramic V60 and cup beside the pouch, warm light.',
    'Subtle orbit, terracotta backdrop and a narrow beam of sunlight.',
    'Slow hero-shot push-in, charcoal background, elegant warm highlights.',
]
NEGATIVE = 'flicker, morphing, warped package, blur, jitter, cuts, subtitles, watermark'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--region', required=True)
    parser.add_argument('--platform', required=True)
    parser.add_argument('--preset', required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if list(args.out.iterdir()):
        raise RuntimeError('Use a new run directory')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one CUDA GPU required')

    start = perf_counter()
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder='vae', torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16).to('cuda')
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    config = dict(creative_idea='Short product advertisements for new specialty coffee bean packaging', model=MODEL, modality='video', execution_method='Job', billing='on-demand',
                  region=args.region, platform=args.platform, preset=args.preset, gpu=torch.cuda.get_device_name(0),
                  started_at=STARTED_AT.isoformat(), load_s=load_s, params=PARAMS,
                  fps=FPS, seed=SEED, negative_prompt=NEGATIVE,
                  torch=str(torch.__version__), diffusers=diffusers.__version__)
    (args.out / 'run.json').write_text(json.dumps(config, indent=2))
    print(f'Model loaded: {load_s:.2f}s', flush=True)

    pipe.set_progress_bar_config(disable=True)
    records = []
    with TemporaryDirectory() as tmp:
        for i, scene in enumerate(SCENES, 1):
            prompt = PRODUCT + scene
            name = f'ad_{i:02d}.mp4'
            path = Path(tmp) / name
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = perf_counter()
            frames = pipe(prompt=prompt, negative_prompt=NEGATIVE,
                          generator=torch.Generator(device='cuda').manual_seed(SEED),
                          **PARAMS).frames[0]
            torch.cuda.synchronize()
            export_to_video(frames, str(path), fps=FPS)
            elapsed = perf_counter() - start
            copyfile(path, args.out / name)
            record = dict(file=name, prompt=prompt, seed=SEED, latency_s=elapsed,
                          peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                          bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (args.out / f'ad_{i:02d}.json').write_text(json.dumps(record, indent=2))
            records.append(record)
            print(f'{i}/10 {name}: {elapsed:.2f}s', flush=True)
            path.unlink()
            del frames

    metrics = dict(config, status='completed', assets=records,
                   latency_s=[r['latency_s'] for r in records],
                   finished_at=datetime.now(timezone.utc).isoformat())
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
