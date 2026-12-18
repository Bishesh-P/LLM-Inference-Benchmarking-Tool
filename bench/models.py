from pydantic import BaseModel


class RunResult(BaseModel):
    model:str
    prompt_id:str
    load_s: float
    prompt_eval_s: float
    eval_s: float
    total_s: float
    output_tokens: int
    tokens_per_sec: float
    output: str
    
    