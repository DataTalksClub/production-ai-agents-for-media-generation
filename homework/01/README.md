# Homework 1 — Coffee Product Ads

Generate ten short video advertisements for a fictional specialty coffee brand using Wan 2.1 T2V 1.3B. The model is loaded once, and videos are generated sequentially on an on-demand Nebius L40S (48 GB).

**Generation:** 832 × 480, 81 frames, 16 FPS, 30 inference steps.

## Run

Configure the Nebius project, subnet and S3 bucket in the Makefile and authenticate the Nebius and AWS CLIs.

```bash
make setup
make submit
make logs
make download  # after completion
make analyze
```

## Results

| Metric | Value |
|---|---:|
| Infrastructure startup | 226.89 s |
| Model download and loading | 824.47 s |
| Median generation latency | 142.568s |
| Projected cost per video (N = 1,000) | 0.06177222395168366 |

Cost per video = `hourly_price / 3600 * ((startup + model_load) / N + median_latency)`.