import json
from bench.models import Extraction
from bench.runner import run_once, validate_output

MODELS = [
    "llama3.2:3b-instruct-q4_K_M",
    "llama3.2:3b-instruct-q8_0",
]

with open("prompts.json") as f:
    PROMPTS = json.load(f)

def make_prompt(text):
    return (
        "Extract info from the text below. Reply with JSON only, using keys: "
        "title (string), sentiment (positive, neutral or negative), "
        "key_points (list of objects with text (string) and importance (integer 1-5)), "
        "confidence (number between 0 and 1).\n\n"
        f"Text: {text}"
    )

for model in MODELS:
    run_once(model, "warmup", "hi")  # load model
    for constrained in (True, False):
        valid, lat, tps, errors = 0, [], [], []
        for p in PROMPTS:
            r = run_once(model, p["id"], make_prompt(p["text"]),
                         schema=Extraction if constrained else None, num_predict=300)
            ok, err = validate_output(r.output, Extraction)
            valid += ok
            lat.append(r.latency_s)
            tps.append(r.tokens_per_sec)
            if err:
                lines = err.splitlines()
                errors.append((p["id"], lines[1] if len(lines) > 1 else lines[0]))
        mode = "constrained" if constrained else "unconstrained"
        print(f"{model} | {mode}: {valid}/{len(PROMPTS)} valid | "
              f"mean latency {sum(lat)/len(lat):.1f}s | "
              f"mean {sum(tps)/len(tps):.1f} tok/s")
        for pid, e in errors:
            print(f"    {pid}: {e}")