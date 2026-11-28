from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

raw = client.responses.with_raw_response.create(model=MODEL, input="Say OK.")

for name in [
    "x-request-id",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "openai-processing-ms",
]:
    print(f"{name:32} {raw.headers.get(name)}")

print("\nReply:", raw.parse().output_text)