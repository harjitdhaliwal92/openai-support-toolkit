import json
import math
import os

from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"  # check the Embeddings guide for the current model name
CHAT_MODEL = "gpt-5.4-mini-2026-03-17"
CACHE_FILE = "ticket_embeddings.json"

client = OpenAI()

# 20 past tickets with how they were solved (fake, but realistic)
TICKETS = [
    {"id": "T01", "text": "All API requests return 401 Unauthorized after we rotated our keys.", "resolution": "Old key still set in the production environment variable; updated the secret and restarted the service."},
    {"id": "T02", "text": "Getting 429 errors even though we are far below our requests per minute.", "resolution": "They hit the tokens-per-minute limit with long documents; added backoff and reduced max_output_tokens."},
    {"id": "T03", "text": "429 insufficient_quota on every call, nothing works.", "resolution": "Prepaid credit balance was zero; customer added credit and enabled auto-recharge."},
    {"id": "T04", "text": "Responses stop in the middle of a sentence.", "resolution": "max_output_tokens set too low; response status was incomplete. Raised the limit."},
    {"id": "T05", "text": "Our JSON parser fails on some model replies.", "resolution": "Switched from prompt-based JSON to Structured Outputs with a strict schema."},
    {"id": "T06", "text": "Model calls the wrong function in our agent.", "resolution": "Tool descriptions overlapped; rewrote them with clear when-to-use guidance."},
    {"id": "T07", "text": "Error: no tool output found for function call.", "resolution": "Code did not send function_call_output with the matching call_id; fixed the loop."},
    {"id": "T08", "text": "Latency jumped from 3 seconds to 30 seconds after changing models.", "resolution": "New model was a reasoning model at high effort; lowered reasoning effort and enabled streaming."},
    {"id": "T09", "text": "Streaming responses arrive all at once instead of word by word.", "resolution": "Corporate proxy buffered server-sent events; disabled buffering for the API route."},
    {"id": "T10", "text": "SSL certificate verify failed when calling the API from our office network.", "resolution": "TLS inspection proxy; added the corporate CA certificate to the client trust store."},
    {"id": "T11", "text": "Model not found error for a model name we used last month.", "resolution": "Model had been retired; migrated to the recommended replacement model."},
    {"id": "T12", "text": "Our monthly bill is much higher than our own token counts.", "resolution": "Reasoning tokens are billed as output tokens and SDK retries counted too; showed usage breakdown."},
    {"id": "T13", "text": "Semantic search returns irrelevant documents.", "resolution": "Documents embedded with one model and queries with another; re-embedded everything with the same model."},
    {"id": "T14", "text": "File search ignores the PDF we uploaded.", "resolution": "File was still processing in the vector store; waited for status completed. PDF was scanned images, so ran OCR first."},
    {"id": "T15", "text": "New employees cannot log in to ChatGPT Enterprise after SSO was enabled.", "resolution": "SCIM provisioning was off; enabled it and re-synced users from the identity provider."},
    {"id": "T16", "text": "Batch job stuck in validating for hours.", "resolution": "Input JSONL had malformed lines; fixed the file format and resubmitted."},
    {"id": "T17", "text": "Same prompt gives different answers each time.", "resolution": "Expected behaviour; lowered temperature where supported and added examples to the prompt."},
    {"id": "T18", "text": "Context length exceeded error after long conversations.", "resolution": "Conversation history grew too large; trimmed old turns and summarised history."},
    {"id": "T19", "text": "Requests time out after 60 seconds on long tasks.", "resolution": "Client timeout too short for long reasoning; increased timeout and used streaming."},
    {"id": "T20", "text": "Unsupported parameter temperature error after switching models.", "resolution": "Reasoning models do not accept temperature; removed the parameter."},
]


def embed(texts):
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def load_index():
    """Embed all tickets once and save to a file, so re-runs cost nothing."""
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            cache = json.load(f)
        if cache.get("model") == EMBED_MODEL and len(cache["vectors"]) == len(TICKETS):
            return cache["vectors"]
    print("Embedding tickets (one API call)...")
    vectors = embed([t["text"] for t in TICKETS])
    with open(CACHE_FILE, "w") as f:
        json.dump({"model": EMBED_MODEL, "vectors": vectors}, f)
    return vectors


def search(query, vectors, k=3):
    query_vector = embed([query])[0]
    scored = [(cosine(query_vector, v), t) for v, t in zip(vectors, TICKETS)]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k]


def draft_answer(query, matches):
    context = "\n".join(
        f"[{t['id']}] Problem: {t['text']} | Resolution: {t['resolution']}" for _, t in matches
    )
    response = client.responses.create(
        model=CHAT_MODEL,
        instructions=(
            "You are an OpenAI API support engineer. Answer the new question using ONLY the past tickets "
            "provided. Cite ticket IDs like [T03]. If the past tickets don't cover it, say so plainly."
        ),
        input=f"Past tickets:\n{context}\n\nNew customer question: {query}",
    )
    return response.output_text


if __name__ == "__main__":
    vectors = load_index()
    print(f"Index ready: {len(vectors)} tickets, {len(vectors[0])} numbers per vector.")
    print("Describe a customer problem (or 'quit').\n")
    while True:
        query = input("Problem: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue
        matches = search(query, vectors)
        for score, t in matches:
            print(f"  {score:.3f}  [{t['id']}] {t['text']}")
        if input("Draft a reply from these tickets? (y/n): ").strip().lower() == "y":
            print("\n" + draft_answer(query, matches) + "\n")