from typing import Literal

from openai import OpenAI
from pydantic import BaseModel

MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()


class Triage(BaseModel):
    category: Literal["auth", "rate_limit", "billing", "bug", "how_to"]
    severity: Literal["low", "medium", "high", "critical"]
    summary: str
    needs_engineering: bool


TICKETS = [
    "Our production chatbot started returning 401 after we rotated keys last night. All users affected.",
    "How do I stream responses in Node.js?",
    "We were charged twice this month and our finance team needs a refund.",
    "The API returns a 500 error for one specific prompt every time. Request ID req_123.",
    "Batch job keeps failing with 429 tokens-per-minute errors during our nightly run.",
]

for ticket in TICKETS:
    response = client.responses.parse(
        model=MODEL,
        instructions="You triage OpenAI API support tickets. Be accurate and concise.",
        input=ticket,
        text_format=Triage,  # the reply is guaranteed to match this schema
    )
    t = response.output_parsed  # already a Triage object, no json.loads needed
    print(f"{t.category:10} {t.severity:8} eng={str(t.needs_engineering):5} | {t.summary}")