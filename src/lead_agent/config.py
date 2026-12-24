import os
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("MODEL", "openai/gpt-oss-120b")
MAX_STEPS = int(os.getenv("MAX_STEPS", "8"))
PRICE_INPUT_PER_M = float(os.getenv("PRICE_INPUT_PER_M", "0.15"))
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "0.75"))


def has_api_key() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))
