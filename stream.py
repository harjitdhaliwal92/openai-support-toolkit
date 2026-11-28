from openai import OpenAI
MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

stream = client.responses.create(
    model=MODEL,
    input="Write 5 short tips for debugging an API integration.",
    stream=True,
)
for event in stream:
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.completed":
        print("\n\nUSAGE:", event.response.usage)