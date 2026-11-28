from openai import OpenAI
MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

# Without state: the model has no memory between calls
r1 = client.responses.create(model=MODEL, input="My name is Harjit.")
r2 = client.responses.create(model=MODEL, input="What is my name?")
print("No state:", r2.output_text)

# With state: link the second call to the first
r3 = client.responses.create(model=MODEL, input="What is my name?", previous_response_id=r1.id)
print("With state:", r3.output_text)

# Headers: what you'd ask a customer for
raw = client.responses.with_raw_response.create(model=MODEL, input="Say hi.")
print("x-request-id:", raw.headers.get("x-request-id"))
print("remaining requests:", raw.headers.get("x-ratelimit-remaining-requests"))
print("remaining tokens:", raw.headers.get("x-ratelimit-remaining-tokens"))
print("reply:", raw.parse().output_text)