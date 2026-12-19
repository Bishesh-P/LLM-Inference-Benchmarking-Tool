from bench.runner import run_once
import statistics

# MODEL = "llama3.2:3b-instruct-q8_0"
MODEL = "llama3.2:3b-instruct-q4_K_M"
PROMPT = "Write a short story about a robot learning to love."

run_once(model=MODEL, prompt_id="warmup", prompt=PROMPT) # disable caching for warmup run

results = []
for i in range(5):
    r = run_once(MODEL, "p1", PROMPT)
    print(f"run {i+1}: {r.tokens_per_sec:.1f} tok/s | {r.total_s:.2f}s", flush=True)
    results.append(r)

tps = [r.tokens_per_sec for r in results]
lat = sorted(r.total_s for r in results)

print(f"\nmedian tok/s: {statistics.median(tps):.1f}")
print(f"mean tok/s:   {statistics.mean(tps):.1f} (stdev {statistics.stdev(tps):.1f})")
print(f"p50 latency:  {statistics.median(lat):.2f}s")
print(f"p95 latency:  {lat[min(len(lat) - 1, int(0.95 * len(lat)))]:.2f}s")