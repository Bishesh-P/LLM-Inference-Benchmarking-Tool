import os
from dotenv import load_dotenv
from groq import Groq
from pydantic import ValidationError
from .models import Judgement

load_dotenv()

JUDGE_MODEL = "qwen/qwen3.8-27b"  
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

RUBRIC = """You are a strict evaluator. Given a source text and a JSON extraction of it,
score the extraction from 1 to 5:
5 = title, sentiment, key points and importance ratings are all accurate and faithful to the text
3 = mostly right but with a notable error (wrong sentiment, missed key point, or invented detail)
1 = mostly wrong or unrelated to the text
Reply with JSON only: {"score": <int 1-5>, "reason": "<one short sentence>"}"""

def judge(source_text: str, output_json: str, retries: int = 1) -> Judgement | None:
    user_msg = f"SOURCE TEXT:\n{source_text}\n\nEXTRACTION:\n{output_json}"
    for _ in range(retries + 1):
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": RUBRIC},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        try:
            return Judgement.model_validate_json(resp.choices[0].message.content)
        except ValidationError:
            continue
    return None