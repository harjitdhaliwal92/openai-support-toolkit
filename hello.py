from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"

client = OpenAI()  # reads OPENAI_API_KEY automatically

response = client.responses.create(
    model=MODEL,
    input="In one sentence, what is a large language model?",
)

print("ANSWER:", response.output_text)
print("RESPONSE ID:", response.id)
print("MODEL USED:", response.model)
print("STATUS:", response.status)
print("USAGE:", response.usage)