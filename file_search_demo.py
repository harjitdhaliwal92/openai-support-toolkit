from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

# 1. A tiny knowledge base the model cannot possibly know
KB = """# Acme Cloud internal support runbook
- Acme API keys expire automatically every 90 days. Expired keys return error ACME-401X.
- Error ACME-7781 means the request came from a blocked region. Fix: use the EU endpoint eu.acme.example.
- Enterprise customers get a dedicated rate limit of 12,000 requests per minute.
- Escalate data-loss reports to the on-call SRE within 15 minutes.
"""
with open("acme_runbook.md", "w") as f:
    f.write(KB)

# 2. Create a vector store and upload the file (OpenAI chunks and embeds it)
store = client.vector_stores.create(name="day4-demo")
with open("acme_runbook.md", "rb") as f:
    uploaded = client.vector_stores.files.upload_and_poll(vector_store_id=store.id, file=f)
print("Vector store:", store.id, "| file status:", uploaded.status)

# 3. Ask questions with the file_search tool
for question in ["What does error ACME-7781 mean and how do I fix it?", "How often do Acme API keys expire?"]:
    response = client.responses.create(
        model=MODEL,
        input=question,
        tools=[{"type": "file_search", "vector_store_ids": [store.id]}],
    )
    print("\nQ:", question)
    print("Output items:", [item.type for item in response.output])
    print("A:", response.output_text)

# 4. Clean up so nothing is left in storage
client.vector_stores.delete(store.id)
client.files.delete(uploaded.id)
print("\nCleaned up.")