import json
import time
from bench.models import Extraction
from bench.runner import run_once, validate_output
from bench.judge import judge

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
    valid, scores, lat, tps, unjudged = 0, [], [], [], 0
    for p in PROMPTS:
        r = run_once(model, p["id"], make_prompt(p["text"]),
                     schema=Extraction, num_predict=300)
        ok, _ = validate_output(r.output, Extraction)
        valid += ok
        lat.append(r.latency_s)
        tps.append(r.tokens_per_sec)

        j = judge(p["text"], r.output)
        if j is None:
            unjudged += 1
        else:
            scores.append(j.score)
            print(f"  {p['id']}: {j.score}/5 - {j.reason}")
        time.sleep(1)  # stay under Groq rate limits

    print(f"\n{model}")
    print(f"  valid {valid}/{len(PROMPTS)} | mean {sum(tps)/len(tps):.1f} tok/s | "
          f"mean latency {sum(lat)/len(lat):.1f}s")
    print(f"  judge mean {sum(scores)/len(scores):.2f}/5 over {len(scores)} judged "
          f"({unjudged} unjudged)\n")