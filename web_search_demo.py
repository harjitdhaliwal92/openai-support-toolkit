from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

response = client.responses.create(
    model=MODEL,
    tools=[{"type": "web_search"}],
    input="What is the latest incident listed on status.openai.com? Include the source link.",
)
print([item.type for item in response.output])
print(response.output_text)