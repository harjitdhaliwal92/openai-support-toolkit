from openai import OpenAI
MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

r = client.responses.create(
    model=MODEL,
    input="Explain HTTP status codes in detail.",
    max_output_tokens=2000,
)
print("STATUS:", r.status)
print("DETAILS:", r.incomplete_details)
print("TEXT:", repr(r.output_text))