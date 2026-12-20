# LLM Inference Benchmarking Tool

An offline command-line tool that benchmarks quantized variants of a local LLM served by [Ollama](https://ollama.com). It measures speed, checks whether outputs conform to a Pydantic schema, and scores output quality with an LLM judge running on [Groq](https://groq.com).

Built to answer a practical question: **when you move from a q8_0 to a q4_K_M quantization, what do you gain in speed, and what do you lose in quality?**

## Features

- **Latency and throughput**: tokens/sec, p50/p95 latency, and cold-start load time, taken from Ollama's own timing data
- **Schema-enforced JSON**: outputs are generated against a Pydantic-derived JSON schema (Ollama's `format` field) and validated with `model_validate_json`
- **LLM-as-judge**: a larger Groq-hosted model scores each extraction against its source text on a 1 to 5 rubric, with its own reply forced into a Pydantic `Judgement` schema
- **Reproducible runs**: every run saves raw per-prompt results (timings, outputs, validation errors, judge reasons) to timestamped JSON files
- **Single command**: models, prompts, and run counts all have defaults

## Project structure

```
LLM_Inference/
├── bench/
│   ├── __init__.py
│   ├── models.py     # Pydantic schemas: RunResult, Extraction, KeyPoint, Judgement
│   ├── runner.py     # Ollama calls, timing, output validation
│   ├── judge.py      # Groq judge
│   └── cli.py        # command-line entry point
├── prompts.json      # 20 test texts
├── results/          # timestamped JSON output per run 
├── .env              # GROQ_API_KEY (not committed)
└── requirements.txt
```

## How it works

1. **Warmup**: each model is called a couple of times first, so load time and cold caches don't pollute the measurements.
2. **Generation**: for each prompt, the model is asked to extract a structured record (title, sentiment, key points with importance ratings, confidence) from a short text. Requests use `temperature=0` and the schema is passed to Ollama through its `format` parameter.
3. **Timing**: Ollama returns durations in nanoseconds. The tool computes:
   - `tokens_per_sec = eval_count / eval_duration`
   - `latency_s = total_duration - load_duration` (model load time is reported separately, since it is a one-off cost and not per-request latency)
4. **Validation**: each output is parsed with `Extraction.model_validate_json`, covering types, the sentiment enum, nested objects, and numeric ranges.
5. **Judging**: one run per prompt is sent to a Groq-hosted model with a rubric. The judge returns `{score, reason}`, validated against a Pydantic schema. The judge does not see which model or quantization produced the output.
6. **Reporting**: a summary table is printed, and raw results are written to `results/<timestamp>_<model>.json`.

## Setup

**Requirements:** Python 3.10+, [Ollama](https://ollama.com) installed and running, a free [Groq API key](https://console.groq.com).

```bash
git clone <YOUR-REPO-LINK>
cd LLM_Inference

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt`:
```
requests
pydantic
groq
python-dotenv
```

Pull the model variants to compare:
```bash
ollama pull llama3.2:3b-instruct-q4_K_M
ollama pull llama3.2:3b-instruct-q8_0
```

Create a `.env` file in the project root (no quotes, no spaces around `=`):
```
GROQ_API_KEY=your_key_here
```
Make sure `.env` is listed in `.gitignore`.

Set the judge model in `bench/judge.py` (`JUDGE_MODEL`) to a chat model available on your Groq account. You can list them with `client.models.list()`. The model used as a judge is `qwen/qwen3.8-27b` 

## Usage

Run from the project root. The `-m` form is required because the package uses relative imports.

```bash
# Full benchmark with defaults (both models, 20 prompts x 3 runs, judge on)
python -m bench.cli

# Quick smoke test
python -m bench.cli --limit 3 --runs 1 --no-judge

# Compare other tags
python -m bench.cli --models llama3.2:1b llama3.2:3b-instruct-q4_K_M
```

| Option | Default | Description |
|---|---|---|
| `--models` | q4_K_M and q8_0 of llama3.2:3b-instruct | One or more Ollama model tags |
| `--prompts` | `prompts.json` | Path to the prompt file |
| `--runs` | `3` | Measured runs per prompt |
| `--warmups` | `2` | Discarded warmup calls per model |
| `--limit` | all | Use only the first N prompts |
| `--no-judge` | off | Skip Groq judging (no API key needed) |
| `--out` | `results` | Output directory for raw JSON |

A full default run makes 120 generations and takes roughly 20 to 25 minutes on a laptop.

## Results

Test machine: Linux laptop, Ollama with partial GPU offload. Model: Llama 3.2 3B Instruct. 20 prompts, `temperature=0`, schema-constrained output, `num_predict=300`.

| Variant | Valid JSON | Mean tok/s | Mean latency | Judge score (1-5) | CPU/GPU split |
|---|---|---|---|---|---|
| q4_K_M | 20/20 | 7.8 | 10.5 s | 4.20 | 63% / 37% |
| q8_0 | 20/20 | 5.6 | 14.7 s | 4.30 | 78% / 22% |

> Replace this table with the output of `python -m bench.cli` for the final numbers.

**Findings**

- **Speed:** q4_K_M generated about 40% faster than q8_0 on my machine (7.8 vs 5.6 tok/s).
- **Quality:** no measurable loss from the smaller quantization. The 0.10 judge-score gap amounts to two points across 20 prompts, within noise. Both variants failed the same prompts, such as mixed-sentiment reviews labeled neutral, so those are limits of a 3B model and not quantization effects.
- **Structured output:** both variants produced schema-valid JSON on 19 to 20 of 20 prompts, with and without constrained decoding. Constrained decoding added no measurable latency overhead. The single unconstrained failure (q8_0, invalid JSON escape on one prompt) is within noise..

## Limitations

- **Offload confound:** the two variants ran with different CPU/GPU splits (63/37 vs 78/22), because q8_0 is larger. Part of the speed gap reflects offload and not quantization alone. A cleaner comparison would pin the same number of GPU layers (`num_gpu`) for both.
- **Machine drift:** tokens/sec varied between sessions on the same hardware (laptop power state, thermals). Compare variants within the same session.
- **Small sample:** 20 prompts, temperature 0, mostly one run judged per prompt. Good enough for a trend, not for precise claims.
- **Judge noise:** the LLM judge scores mostly 3 or 5 and is not perfectly consistent. Read the per-prompt reasons in the results files, not only the mean.
- **Non-streaming:** time to first token is not measured, because requests are non-streaming. Prompt-evaluation time is the closest proxy.

## Possible extensions

- Interleaved runs across variants to control for machine drift
- Streaming mode for true time-to-first-token and inter-token latency
- `--num-gpu` flag to pin offload layers
- Concurrency sweeps (requests in parallel) for throughput scaling
- More models and quantization levels (q2, q3, q5, fp16) and a harder schema
- Multiple judge models, and judge-agreement checks

## Tech stack

Python, Ollama, Pydantic, Groq