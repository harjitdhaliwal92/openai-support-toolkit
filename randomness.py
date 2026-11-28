from openai import OpenAI
MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

for i in range(3):
    r = client.responses.create(model=MODEL,temperature=0, input="Give me a creative name for a support bot. Name only.")
    print(i + 1, r.output_text)