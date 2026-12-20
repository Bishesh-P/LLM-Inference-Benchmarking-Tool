import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from .models import Extraction
from .runner import run_once, validate_output

DEFAULT_MODELS = [
    "llama3.2:3b-instruct-q4_K_M",
    "llama3.2:3b-instruct-q8_0",
]

def make_prompt(text):
    return (
        "Extract info from the text below. Reply with JSON only, using keys: "
        "title (string), sentiment (positive, neutral or negative), "
        "key_points (list of objects with text (string) and importance (integer 1-5)), "
        "confidence (number between 0 and 1).\n\n"
        f"Text: {text}"
    )

def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]

def bench_model(model, prompts, runs, warmups, use_judge):
    for _ in range(warmups):
        run_once(model, "warmup", "hi")

    judge_fn = None
    if use_judge:
        from .judge import judge as judge_fn

    rows = []
    for p in prompts:
        for i in range(runs):
            r = run_once(model, p["id"], make_prompt(p["text"]),
                         schema=Extraction, num_predict=300)
            ok, err = validate_output(r.output, Extraction)
            row = {
                "prompt_id": p["id"], "run": i,
                "latency_s": r.latency_s, "tokens_per_sec": r.tokens_per_sec,
                "output_tokens": r.output_tokens,
                "valid": ok, "error": err, "output": r.output,
                "judge_score": None, "judge_reason": None,
            }
            if judge_fn and i == 0:  # judge one run per prompt
                j = judge_fn(p["text"], r.output)
                if j:
                    row["judge_score"], row["judge_reason"] = j.score, j.reason
                time.sleep(1)  # Groq rate limits
            rows.append(row)
            print(f"  {model} {p['id']} run {i+1}/{runs}: "
                  f"{r.tokens_per_sec:.1f} tok/s, valid={ok}", flush=True)
    return rows

def summarize(model, rows):
    tps = [r["tokens_per_sec"] for r in rows]
    lat = [r["latency_s"] for r in rows]
    scores = [r["judge_score"] for r in rows if r["judge_score"] is not None]
    return {
        "model": model,
        "valid": f"{sum(r['valid'] for r in rows)}/{len(rows)}",
        "tps_median": statistics.median(tps),
        "tps_stdev": statistics.stdev(tps) if len(tps) > 1 else 0.0,
        "lat_p50": statistics.median(lat),
        "lat_p95": pct(lat, 0.95),
        "judge_mean": statistics.mean(scores) if scores else None,
    }

def main():
    ap = argparse.ArgumentParser(description="Benchmark Ollama model variants")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--runs", type=int, default=3, help="runs per prompt")
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="use first N prompts")
    ap.add_argument("--no-judge", action="store_true", help="skip Groq judging")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    with open(args.prompts) as f:
        prompts = json.load(f)[: args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    summaries = []
    for model in args.models:
        rows = bench_model(model, prompts, args.runs, args.warmups, not args.no_judge)
        safe = model.replace(":", "_").replace("/", "_")
        (out_dir / f"{stamp}_{safe}.json").write_text(json.dumps(rows, indent=2))
        summaries.append(summarize(model, rows))

    print(f"\n{'model':32} {'valid':>7} {'tok/s':>7} {'±':>5} {'p50 s':>7} {'p95 s':>7} {'judge':>6}")
    for s in summaries:
        judge = f"{s['judge_mean']:.2f}" if s["judge_mean"] is not None else "-"
        print(f"{s['model']:32} {s['valid']:>7} {s['tps_median']:>7.1f} "
              f"{s['tps_stdev']:>5.1f} {s['lat_p50']:>7.1f} {s['lat_p95']:>7.1f} {judge:>6}")

if __name__ == "__main__":
    main()