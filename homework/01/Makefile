.DEFAULT_GOAL := help
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

# On-demand L40S. Edit here, or override variables on the make command line.
PROJECT_ID ?= project
REGION ?= eu-north1
SUBNET_ID ?= vpcsubnet
BUCKET ?= hw1-coffee-ads-euw1
GPU_PLATFORM ?= gpu-l40s-a
GPU_PRESET ?= 1gpu-8vcpu-32gb
MAX_PRICE ?= 1.80
RUN_ID ?= coffee-ads-004
IMAGE ?= docker.io/mnrozhkov/santa-worker:v0.1.0
DISK_SIZE ?= 100Gi
TIMEOUT ?= 1h
PYTHON ?= python3

COURSE := $(abspath ../..)
COURSE_CODE := $(COURSE)/01-consistent-media-generation-on-serverless-gpus/code
LOCAL := results/$(RUN_ID)
S3 := aws s3 --endpoint-url https://storage.$(REGION).nebius.cloud
REMOTE := s3://$(BUCKET)/hw1/$(RUN_ID)
JOB := nebius ai job
JOB_GET := $(JOB) get-by-name --name "$(RUN_ID)" --parent-id "$(PROJECT_ID)"
JOB_ARGS = --parent-id "$(PROJECT_ID)" --name "$(RUN_ID)" \
 --image "$(IMAGE)" --platform "$(GPU_PLATFORM)" --preset "$(GPU_PRESET)" \
 --disk-size "$(DISK_SIZE)" --timeout "$(TIMEOUT)" --restart-policy never \
 --subnet-id "$(SUBNET_ID)" --volume "$$(cat "$(LOCAL)/bucket.id"):/data:rw" \
 --container-command python \
 --args "/data/hw1/$(RUN_ID)/generate_ads.py --out /data/hw1/$(RUN_ID)/artifacts --region $(REGION) --platform $(GPU_PLATFORM) --preset $(GPU_PRESET)"

.PHONY: help setup price check dry-run submit status logs wait download analyze cancel clean-remote
help:
	@printf '%s\n' 'make setup        install local analysis dependencies (once)' 'make price        check on-demand quote' 'make dry-run      validate configuration without creating a Job' 'make submit       submit one on-demand Job' 'make status       show Job state' 'make logs         follow logs' 'make wait         wait for terminal state' 'make download     retrieve videos, metrics and Job logs' 'make analyze      calculate homework answers' 'make cancel       cancel Job' 'make clean-remote delete verified remote run artifacts'

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install 'pydantic>=2,<3'
	PYTHONPATH="$(COURSE_CODE)" .venv/bin/python -c 'from common import calculate_cost'

price:
	@mkdir -p "$(LOCAL)"
	@nebius billing v1alpha1 calculator estimate \
	 --resource-spec-compute-instance-spec-parent-id "$(PROJECT_ID)" \
	 --resource-spec-compute-instance-spec-resources-platform "$(GPU_PLATFORM)" \
	 --resource-spec-compute-instance-spec-resources-preset "$(GPU_PRESET)" \
	 --format json > "$(LOCAL)/price.latest.json"
	@jq -er '.hourly_cost.general.total.cost' "$(LOCAL)/price.latest.json"
	@$(PYTHON) -c 'import json,sys; from decimal import Decimal as D; p=D(str(json.load(open(sys.argv[1]))["hourly_cost"]["general"]["total"]["cost"])); assert p.is_finite() and 0<p<=D(sys.argv[2]), f"Quote {p} exceeds budget {sys.argv[2]} or is invalid"' "$(LOCAL)/price.latest.json" "$(MAX_PRICE)"

check:
	@test -x .venv/bin/python || { echo 'Run make setup'; exit 1; }
	@test -f generate_ads.py
	@printf '%s\n' "$(RUN_ID)" | grep -Eq '^[a-z][a-z0-9-]*[a-z0-9]$$'
	@mkdir -p "$(LOCAL)"
	@nebius storage bucket list --parent-id "$(PROJECT_ID)" --format json > "$(LOCAL)/buckets.json"
	@jq -er --arg name "$(BUCKET)" '[.items[] | select(.metadata.name == $$name) | .metadata.id] | if length == 1 then .[0] else error("Bucket not found or ambiguous in selected project") end' "$(LOCAL)/buckets.json" > "$(LOCAL)/bucket.id"
	@$(S3) ls "s3://$(BUCKET)/" >/dev/null

dry-run: check price
	$(JOB) create $(JOB_ARGS) --dry-run

submit: dry-run
	@if $(JOB_GET) --format json >/dev/null 2>&1; then echo 'Job already exists; use make status'; exit 1; fi
	@test ! -e "$(LOCAL)/submitted" || { echo 'Submission attempted already; inspect status before any new run'; exit 1; }
	@echo "On-demand $(GPU_PLATFORM), quote $$(jq -r '.hourly_cost.general.total.cost' "$(LOCAL)/price.latest.json") USD/hour, timeout $(TIMEOUT); disk/storage extra."
	@read -r -p 'Launch paid Job in $(REGION)? [y/N] ' answer; test "$$answer" = y
	@cp generate_ads.py "$(LOCAL)/generate_ads.py"
	@cp "$(LOCAL)/price.latest.json" "$(LOCAL)/price-at-submit.json"
	$(S3) cp generate_ads.py "$(REMOTE)/generate_ads.py"
	@mkdir "$(LOCAL)/submitted"
	$(JOB) create $(JOB_ARGS) --async | tee "$(LOCAL)/submission.log"

status:
	$(JOB_GET)

logs:
	@id=$$($(JOB_GET) --format json | jq -er '.metadata.id'); $(JOB) logs "$$id" --follow

wait:
	@while true; do state=$$($(JOB_GET) --format json | jq -er '.status.state'); echo "$$state"; case "$$state" in COMPLETED|FAILED|ERROR|CANCELLED|CANCELED|STOPPED|PREEMPTED) break;; esac; sleep 30; done

download:
	@mkdir -p "$(LOCAL)"
	$(JOB_GET) --format json > "$(LOCAL)/job.json.tmp"
	@mv "$(LOCAL)/job.json.tmp" "$(LOCAL)/job.json"
	$(S3) cp "$(REMOTE)/" "$(LOCAL)/" --recursive
	@id=$$(jq -er '.metadata.id' "$(LOCAL)/job.json"); $(JOB) logs "$$id" > "$(LOCAL)/job.log.tmp" 2>&1 && mv "$(LOCAL)/job.log.tmp" "$(LOCAL)/job.log" || { echo 'Log download failed; artifacts already copied; retry download'; exit 1; }
	@echo 'Saved to $(LOCAL)'

analyze:
	@rate="$(PRICE_PER_HOUR)"; provisional=; if [ -z "$$rate" ]; then rate=$$(jq -er '.hourly_cost.general.total.cost' "$(LOCAL)/price-at-submit.json"); provisional=--quoted-price; fi; \
	 PYTHONPATH="$(COURSE_CODE)" .venv/bin/python analyze.py "$(LOCAL)" --price-per-hour "$$rate" $$provisional $(if $(STARTUP_S),--startup-s "$(STARTUP_S)",)
	@git -C "$(COURSE)" rev-parse HEAD > "$(LOCAL)/course_commit.txt"

cancel:
	@id=$$($(JOB_GET) --format json | jq -er '.metadata.id'); $(JOB) cancel --id "$$id"

clean-remote:
	@test -s "$(LOCAL)/analysis.json" && test -f "$(LOCAL)/job.log"
	@$(JOB_GET) --format json | jq -e '.status.state == "COMPLETED"' >/dev/null
	@$(PYTHON) -c 'import json,sys,hashlib; from pathlib import Path; p=Path(sys.argv[1]); m=json.loads((p/"analysis.json").read_text()); assert len(m["assets"])==10; assert all(hashlib.sha256((p/"artifacts"/a["file"]).read_bytes()).hexdigest()==a["sha256"] for a in m["assets"])' "$(LOCAL)"
	@read -r -p 'Delete remote copies of this run? [y/N] ' answer; test "$$answer" = y
	$(S3) rm "$(REMOTE)/" --recursive
