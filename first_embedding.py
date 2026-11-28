from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"
client = OpenAI()

response = client.embeddings.create(model=EMBED_MODEL, input="My API key stopped working.")
vector = response.data[0].embedding

print("Numbers in the vector:", len(vector))
print("First 5 numbers:", [round(x, 4) for x in vector[:5]])
print("Tokens used:", response.usage.total_tokens)