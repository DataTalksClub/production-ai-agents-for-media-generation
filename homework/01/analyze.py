import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import median

from common import calculate_cost


def timestamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--price-per-hour', type=float, required=True)
    parser.add_argument('--startup-s', type=float)
    parser.add_argument('--quoted-price', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.price_per_hour) or args.price_per_hour <= 0:
        parser.error('Enter the actual positive hourly compute price')

    job = json.loads((args.run / 'job.json').read_text())
    if job['status']['state'] != 'COMPLETED':
        raise ValueError('Job did not complete successfully')
    if args.startup_s is None:
        meta, status = job['metadata'], job['status']
        created = meta.get('created_at') or meta.get('createdAt')
        started = status.get('started_at') or status.get('startedAt')
        if not created or not started:
            parser.error('Missing Job timestamps; supply measured --startup-s explicitly')
        startup_s = (timestamp(started) - timestamp(created)).total_seconds()
        startup_source = 'job.metadata.created_at to job.status.started_at'
    else:
        startup_s = args.startup_s
        startup_source = 'manual measurement'

    if not math.isfinite(startup_s) or startup_s < 0:
        parser.error('Invalid startup time')
    artifacts = args.run / 'artifacts'
    metrics = json.loads((artifacts / 'metrics.json').read_text())
    records = metrics['assets']
    if (metrics['status'] != 'completed' or len(records) != 10
            or len(metrics['latency_s']) != 10
            or {a['file'] for a in records} != {f'ad_{i:02d}.mp4' for i in range(1, 11)}):
        raise ValueError('HW1 requires ten completed generations')
    for asset in records:
        path = artifacts / asset['file']
        if path.stat().st_size != asset['bytes'] or asset['bytes'] <= 0:
            raise ValueError(f'Invalid size: {path}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError(f'Checksum mismatch: {path}')

    metrics.update(job_id=job['metadata']['id'], startup_s=startup_s,
                   startup_source=startup_source, price_per_hour=args.price_per_hour,
                   price_source='pre-run quote (provisional)' if args.quoted_price else 'actual rate supplied by user',
                   median_s=median(metrics['latency_s']))
    metrics['cost'] = calculate_cost(startup_s=startup_s, ready_s=metrics['load_s'],
                                     latency_s=metrics['latency_s'], price_per_hour=args.price_per_hour,
                                     counts=(1, 10, 100, 1000))
    (args.run / 'analysis.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')
    print(f"Startup: {startup_s:.3f}s | Model load: {metrics['load_s']:.3f}s | Median: {metrics['median_s']:.3f}s")
    print(json.dumps(metrics['cost'], indent=2))
    answers = dict(creative_idea=metrics['creative_idea'], model=metrics['model'],
                   modality=metrics['modality'], execution_method=metrics['execution_method'],
                   gpu=metrics['gpu'], median_generation_latency_s=metrics['median_s'],
                   projected_cost_per_asset_n1000_usd=metrics['cost']['projected_compute_usd_per_asset']['1000'],
                   price_source=metrics['price_source'])
    (args.run / 'homework_answers.json').write_text(json.dumps(answers, indent=2) + '\n')
    if args.quoted_price:
        print('Provisional cost: verify actual billed compute rate and rerun with PRICE_PER_HOUR.')


if __name__ == '__main__':
    main()
