import requests
from .models import RunResult
from pydantic import BaseModel,ValidationError

OLLAMA_URL = "http://localhost:11434/api/generate"
NS = 1e9

def run_once(model: str,prompt_id: str, prompt: str,schema:type[BaseModel]|None=None,num_predict = 100) -> RunResult:
    payload={"model": model,
            "prompt": prompt,
            "stream": False,
            "options":{"temprature": 0, "num_predict": num_predict,"num_gpu": 12}}
    if schema:
        payload['format'] = schema.model_json_schema()
    r = requests.post(OLLAMA_URL,json=payload,timeout=300)
    r.raise_for_status()   
    d = r.json()
    return RunResult(model=model,
                     prompt_id=prompt_id,
                     load_s=d["load_duration"]/NS,
                     prompt_eval_s=d["prompt_eval_duration"]/NS,
                     eval_s=d["eval_duration"]/NS,
                     total_s=d["total_duration"]/NS,
                     latency_s=(d["total_duration"] - d["load_duration"]) / NS,
                     output_tokens=d["eval_count"],
                     tokens_per_sec=d["eval_count"]/(d["eval_duration"]/NS),
                     output=d["response"])

def validate_output(output: str, schema: type[BaseModel]) -> tuple[bool, str | None]:
    try:
        schema.model_validate_json(output)
        return True, None
    except ValidationError as e:
        return False, str(e)