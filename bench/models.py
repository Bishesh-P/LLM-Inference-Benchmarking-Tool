from pydantic import BaseModel,Field
from typing import Literal


class RunResult(BaseModel):
    model:str
    prompt_id:str
    load_s: float
    prompt_eval_s: float
    eval_s: float
    total_s: float
    latency_s: float 
    output_tokens: int
    tokens_per_sec: float
    output: str

class Extraction(BaseModel):
    title: str
    sentiment: Literal["positive", "neutral", "negative"]
    key_points: list[KeyPoint]
    confidence: float = Field(ge=0, le=1)

class KeyPoint(BaseModel):
    text: str
    importance: int = Field(ge=1, le=5)

class Judgement(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str
    