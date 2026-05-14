# IDS Research Monorepo

This workspace contains two intrusion-detection research projects organized as a maintainable monorepo:

- `Spider_model`: SPIDER semi-supervised continual IDS experiments.
- `CITADEL_model`: CITADEL self-supervised continual anomaly detection.

Shared infrastructure lives in `shared/`, datasets live under `datasets/`, and cross-project comparisons live in `benchmarks/`.

## Layout

```text
IDS/
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── shared/
│   ├── configs/
│   ├── metrics/
│   ├── preprocessing/
│   ├── trainers/
│   ├── utils/
│   └── visualization/
├── Spider_model/
│   ├── configs/
│   ├── scripts/
│   ├── src/spider/
│   ├── tests/
│   └── outputs/
├── CITADEL_model/
│   ├── configs/
│   ├── scripts/
│   ├── src/citadel/
│   ├── tests/
│   └── outputs/
└── benchmarks/
```

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-common.txt
pip install -e Spider_model
pip install -e CITADEL_model
```

## Run Spider

```bash
python Spider_model/scripts/train_spider.py --dataset KDDCUP99 --mock_data --epochs 1
```

## Run CITADEL

```bash
python CITADEL_model/scripts/run_citadel.py --config CITADEL_model/configs/default.yaml --max-samples 5000
```

## Benchmark Reports

```bash
python benchmarks/evaluation_scripts/compare_results.py ^
  --spider-report Spider_model/outputs/reports/results.json ^
  --citadel-report CITADEL_model/outputs/reports/summary.json
```

