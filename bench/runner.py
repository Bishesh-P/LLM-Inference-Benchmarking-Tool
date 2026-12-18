import requests
from .models import RunResult

OLLAMA_URL = "http://localhost:11434/api/generate"
NS = 1e9

def run_once(model: str,prompt_id: str, prompt: str) -> RunResult:
    r = requests.post(OLLAMA_URL, json=
                      {"model": model,
                       "prompt": prompt,
                       "stream": False,
                       "options":{"temprature": 0}},timeout=300)
    r.raise_for_status()
    d = r.json()
    return RunResult(model=model,
                     prompt_id=prompt_id,
                     load_s=d["load_duration"]/NS,
                     prompt_eval_s=d["prompt_eval_duration"]/NS,
                     eval_s=d["eval_duration"]/NS,
                     total_s=d["total_duration"]/NS,
                     output_tokens=d["eval_count"],
                     tokens_per_sec=d["eval_count"]/(d["eval_duration"]/NS),
                     output=d["response"])
