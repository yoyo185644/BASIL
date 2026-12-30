# BASIL

Code for **BASIL**, from the paper *An Efficient Root Cause Analysis System for Microservices with Indexed Telemetry and LLM Agents*.

BASIL diagnoses microservice incidents with an LLM agent that never reads raw telemetry. Metrics, logs and traces are first turned into a compact evidence index; the agent then answers a query ("what failed between 14:00 and 14:30, when, and why?") by calling a few small tools over that index.

```
 metrics, logs, traces
        │
        ├──► evidence index ─────────────┐
        │    (basil.index, no LLM)       ▼
        │                          agent (basil.agent, LLM)
        │                          overview → component / timeline → answer
        │                                ▲
        └──► screening ──────────────────┘
             (basil.screening, no LLM)
             ranked candidates, a starting point only
```

1. **Index.** Logs become per-minute template counts; traces become per-minute and 10-second call statistics per component.
2. **Screening.** A deterministic, index-based ranking of (component, reason, time) candidates.
3. **Agent.** For each incident, the agent sees the screening candidates and the most specifically changed components, inspects a few of them, and answers. It makes at most 8 tool calls. The occurrence time is read from the metric onsets of the component it names.

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Run every command from the repository root. To check the installation without the dataset or an API key (about 20 s):

```bash
python -m unittest discover -s tests
```

This runs the whole pipeline for all four systems on small synthetic data with a scripted stand-in for the LLM.

## Data

The code works with the [OpenRCA](https://github.com/microsoft/OpenRCA) benchmark. The data is not part of this repository. Download it from the link in the [OpenRCA README](https://github.com/microsoft/OpenRCA#readme) and place it (or a symlink to it) at `dataset/`:

```
dataset/
├── Telecom/            query.csv, record.csv, telemetry/<YYYY_MM_DD>/{metric,trace}/
├── Bank/               query.csv, record.csv, telemetry/<YYYY_MM_DD>/{metric,trace,log}/
└── Market/
    ├── cloudbed-1/     same layout as Bank
    └── cloudbed-2/     same layout as Bank
```

### Prebuilt telemetry index

`evidence_index/` holds the telemetry index already built for the benchmark queries. Unpack it into `cache/` to skip step 1 below:

```bash
mkdir -p cache
for f in evidence_index/*.tar.gz; do tar xzf "$f" -C cache; done
```

| Archive | Contents after unpacking |
|---|---|
| `raw_evidence_<dataset>.tar.gz` | `cache/raw_evidence/<dataset>/<day>_{log,trace,fine,edge}.pkl`: log template counts per minute, call statistics per minute, call statistics per 10 seconds, and caller-callee statistics per minute |
| `window_records.tar.gz` | `cache/view_M/<dataset>_<row>.pkl` and `cache/onsets/<dataset>_<row>.pkl`: the changed metrics and the onset estimates of each query window |

The code reads the `log`, `trace` and `fine` files. The `edge` files and the window records are included for inspection; the agent computes the window records again for each query. The index is derived from the OpenRCA telemetry and contains no labels. The files are Python pickles, so load them only from a source you trust. Metrics are read from the original CSV files, so the dataset is still needed.

## LLM access

Only the agent step needs an LLM. Settings come from environment variables:

```bash
cp .env.example .env         # then fill in BASIL_LLM_API_KEY
set -a; . ./.env; set +a
```

`BASIL_LLM_PROVIDER` is `anthropic` (Anthropic Messages API or a compatible endpoint) or `openai` (OpenAI chat completions or a compatible endpoint; also run `pip install openai`). `.env.example` is set up for `deepseek-v4-flash` through DeepSeek's Anthropic-compatible endpoint. `BASIL_LLM_BASE_URL` is always required, and the SDKs' own variables such as `ANTHROPIC_BASE_URL` are ignored, so a key is only ever sent to the endpoint you name. `.env` is git-ignored.

## Usage

```bash
# 1. Evidence index: writes cache/raw_evidence/ (existing files are kept)
python -m basil.index.build Bank

# 2. Screening: writes results/Bank/screening.csv
python -m basil.screening.run --dataset Bank

# 3. Look at the tool outputs for one query, without calling an LLM
python -m basil.agent.run --dataset Bank --rows 0 --dry

# 4. Agent (calls the LLM API): writes results/Bank/basil.csv and one message trace per query
python -m basil.agent.run --dataset Bank

# 5. Accuracy, overall and by difficulty
python -m basil.evaluation.report --dataset Bank
```

Dataset names are `Telecom`, `Bank`, `Market/cloudbed-1` and `Market/cloudbed-2`. `--rows 0,1,2` limits steps 2 to 4 to some queries, and `--tag NAME` keeps several agent runs apart. Screening also uses the incidents it has already processed in the same run, so with `--rows` the ranking can differ from that of a full run; use a full run for evaluation. Steps 1 and 4 resume where they stopped. A query that ends with an API error is recorded with score 0 and an `error` message; running step 4 again retries it.

> **The index covers only the time around the queries.** `basil.index.build` reads the query windows from `query.csv` and processes logs and traces within about 3 hours before and after each window, not whole days. For queries outside these ranges, update `query.csv` and rebuild with `--force`.

To run all steps in order:

```bash
scripts/run_all.sh                 # all four datasets; calls the LLM API
scripts/run_all.sh Telecom Bank    # only these
```

## Configuration

- [`configs/runs.yaml`](configs/runs.yaml): agent settings, such as the number of tool calls, the temperature and `host_hint` (a paragraph about host faults added to the prompt when a host is among the three most changed components). `--host-hint on|off` overrides the last one.
- `configs/datasets/`: screening settings.
- `configs/reason_mapping/`: which metrics show each failure reason, written by an LLM from metric names and value profiles. `python -m basil.index.reason_mapping` generates new files, which will differ in detail; this calls the LLM API.
- `configs/clock_offsets.json`: offset between the metric and trace clocks of each system.

## Repository structure

```
basil/
  index/        evidence index: log/trace aggregation, metric changes, onsets, symptoms, reason mapping
  screening/    deterministic candidate ranking; adapters/ holds the system-specific parts
  agent/        view.py (tool outputs), prompts.py, runner.py (agent loop), run.py (command line)
  evaluation/   openrca.py (OpenRCA's scoring function), report.py (accuracy tables)
  common/       configuration, I/O, query parsing, reason-metric matching
  llm.py        LLM client
  settings.py   paths and run configuration
configs/
  runs.yaml             agent settings
  datasets/             screening settings
  reason_mapping/       failure reason -> metrics
  candidates/           candidate components and reasons, from OpenRCA
  clock_offsets.json    offset between metric and trace clocks
evidence_index/         prebuilt telemetry index (compressed)
scripts/run_all.sh      the full pipeline
tests/                  synthetic data generator and end-to-end test
```

`dataset/`, `cache/` and `results/` are created locally and git-ignored.

## Citation

```bibtex
@misc{basil,
  title  = {An Efficient Root Cause Analysis System for Microservices with Indexed Telemetry and {LLM} Agents},
  author = {Yao, Yuanyuan and Jin, Zhexin and Li, Tianyi and Ang, Yihao and Xia, Kaiwen and Chen, Lu and Tung, Anthony K. H.},
  note   = {Manuscript}
}
```

If you use the benchmark, please also cite [OpenRCA](https://github.com/microsoft/OpenRCA#-citation) (Xu et al., ICLR 2025).

## Acknowledgements

Parts of this repository are derived from [OpenRCA](https://github.com/microsoft/OpenRCA); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
