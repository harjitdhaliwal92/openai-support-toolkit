from openai import OpenAI
MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

for style in ["You are a pirate.", "You are a formal enterprise support engineer. Be concise."]:
    r = client.responses.create(
        model=MODEL,
        instructions=style,
        input="My API calls fail with 401. What should I check?",
    )
    print("---", style, "\n", r.output_text, "\n")