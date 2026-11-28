from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"
client = OpenAI()

tools = [{
    "type": "function",
    "name": "get_order_status",
    "description": "Get the shipping status of a customer's order.",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "The order number, e.g. A123"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    "strict": True,
}]

for question in ["Where is my order A123?", "What's the capital of Canada?"]:
    response = client.responses.create(model=MODEL, input=question, tools=tools)
    print(f"\nQUESTION: {question}")
    for item in response.output:
        print("  output item type:", item.type)
        if item.type == "function_call":
            print("    name     :", item.name)
            print("    arguments:", item.arguments, "(type:", type(item.arguments).__name__, ")")
            print("    call_id  :", item.call_id)
    print("  output_text:", repr(response.output_text))