from bench.runner import run_once
import statistics

MODEL = "llama3.2:3b-instruct-q4_K_M"
PROMPT = "Write a short story about a robot learning to love."

run_once(model=MODEL, prompt_id="warmup", prompt=PROMPT) # disable caching for warmup run

results = []
for i in range(5):
    r = run_once(MODEL, "p1", PROMPT)
    print(f"run {i+1}: {r.tokens_per_sec:.1f} tok/s | {r.total_s:.2f}s", flush=True)
    results.append(r)

