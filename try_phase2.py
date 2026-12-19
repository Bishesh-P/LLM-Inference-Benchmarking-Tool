from bench.models import Extraction
from bench.runner import run_once, validate_output

MODEL = "llama3.2:3b-instruct-q4_K_M"
TEXTS = [
    "The new laptop is fast and the screen is gorgeous, but the battery barely lasts four hours.",
    "Service was slow and the food arrived cold. I won't be coming back.",
    "The meeting is moved to Thursday at 3pm in the main conference room.",
]

def make_prompt(text):
    return (
        "Extract info from the text below. Reply with JSON only, using keys "
        "title (string), sentiment (positive, neutral or negative), "
        f"key_points (list of strings).\n\nText: {text}"
    )

run_once(MODEL, "warmup", "hi")  # load model

for constrained in (True, False):
    valid = 0
    for i, t in enumerate(TEXTS):
        r = run_once(MODEL, f"t{i}", make_prompt(t),
                     schema=Extraction if constrained else None, num_predict=300)
        ok, err = validate_output(r.output, Extraction)
        valid += ok
        print(f"constrained={constrained} t{i}: valid={ok} | {r.latency_s:.1f}s")
        if err:
            print("   ", err.splitlines()[0])
    print(f"-> validity {valid}/{len(TEXTS)}\n")