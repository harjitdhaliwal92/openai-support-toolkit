import tiktoken

# o200k_base is the tokenizer used by recent OpenAI models
enc = tiktoken.get_encoding("o200k_base")

samples = {
    "English": "Our production chatbot is returning errors for every user since 9 AM.",
    "Code": "for i in range(10):\n    print(f'retry {i}')",
    "Punjabi": "ਸਾਡਾ ਚੈਟਬੋਟ ਸਵੇਰੇ ਨੌਂ ਵਜੇ ਤੋਂ ਕੰਮ ਨਹੀਂ ਕਰ ਰਿਹਾ।",
    "JSON": '{"order_id": 12345, "status": "shipped"}',
}

for name, text in samples.items():
    tokens = enc.encode(text)
    print(f"{name:8} chars={len(text):3}  words={len(text.split()):2}  tokens={len(tokens)}")

print()
print("How 'troubleshooting' splits:", [enc.decode([t]) for t in enc.encode("troubleshooting unbelievable")])