import math

from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"
client = OpenAI()


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


query = "My API key stopped working"
sentences = [
    "401 unauthorized after we rotated credentials",
    "Authentication fails with our new secret",
    "How do I stream responses in Node.js?",
    "What's a good recipe for butter chicken?",
]

response = client.embeddings.create(model=EMBED_MODEL, input=[query] + sentences)  # one call, many texts
vectors = [item.embedding for item in response.data]

for sentence, vector in zip(sentences, vectors[1:]):
    print(f"{cosine(vectors[0], vector):.3f}  {sentence}")