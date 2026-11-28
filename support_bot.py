import json

from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"
MAX_TOOL_ROUNDS = 5  # safety guard so a confused model can't loop forever

client = OpenAI()

# ---------- 1. Fake back-end data (in real life: databases and internal APIs) ----------
ACCOUNTS = {
    "org-acme": {"tier": "Tier 2", "credit_balance_usd": 0.00, "monthly_spend_limit_usd": 500, "spend_this_month_usd": 120},
    "org-globex": {"tier": "Tier 4", "credit_balance_usd": 2300.00, "monthly_spend_limit_usd": 10000, "spend_this_month_usd": 10000},
    "org-initech": {"tier": "Tier 1", "credit_balance_usd": 45.00, "monthly_spend_limit_usd": 100, "spend_this_month_usd": 12},
}
STATUS = {"default": "operational", "image-model": "degraded performance"}


# ---------- 2. The Python functions the model is allowed to ask for ----------
def lookup_account(org_id):
    account = ACCOUNTS.get(org_id)
    if account is None:
        return {"error": f"No organization found with id {org_id}"}
    return {"org_id": org_id, **account}


def check_service_status(component):
    return {"component": component, "status": STATUS.get(component, STATUS["default"])}


def create_escalation(org_id, summary, severity):
    ticket_id = f"ESC-{abs(hash((org_id, summary))) % 10000:04d}"
    print(f"   [system] Escalation {ticket_id} created ({severity}) for {org_id}")
    return {"ticket_id": ticket_id, "status": "created"}


FUNCTIONS = {
    "lookup_account": lookup_account,
    "check_service_status": check_service_status,
    "create_escalation": create_escalation,
}

# ---------- 3. Tool definitions: what the model sees ----------
TOOLS = [
    {
        "type": "function",
        "name": "lookup_account",
        "description": "Look up a customer's OpenAI organization: usage tier, prepaid credit balance, "
                       "monthly spend limit and spend so far this month. Use for billing, quota or 429 questions.",
        "parameters": {
            "type": "object",
            "properties": {
                "org_id": {"type": "string", "description": "Organization ID, starts with 'org-'"},
            },
            "required": ["org_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "check_service_status",
        "description": "Check whether an OpenAI component is operational or having an incident.",
        "parameters": {
            "type": "object",
            "properties": {
                "component": {"type": "string", "description": "Component name, e.g. 'default' or 'image-model'"},
            },
            "required": ["component"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "create_escalation",
        "description": "Escalate to a human engineer. Only use when the issue cannot be solved with the other tools.",
        "parameters": {
            "type": "object",
            "properties": {
                "org_id": {"type": "string"},
                "summary": {"type": "string", "description": "One-paragraph summary of the problem and what was checked"},
                "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            },
            "required": ["org_id", "summary", "severity"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

INSTRUCTIONS = (
    "You are a friendly, concise OpenAI API support assistant. "
    "Always look up the customer's account before answering billing, quota or rate-limit questions. "
    "Explain the cause in plain language and give numbered next steps. "
    "Never invent account data: only use what the tools return."
)


# ---------- 4. Run one tool call safely ----------
def run_tool(name, arguments_json):
    if name not in FUNCTIONS:
        return {"error": f"Unknown tool '{name}'"}
    try:
        args = json.loads(arguments_json)
    except json.JSONDecodeError:
        return {"error": "Arguments were not valid JSON"}
    try:
        return FUNCTIONS[name](**args)
    except Exception as exc:  # a broken tool must not crash the whole bot
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------- 5. The loop: model -> tool calls -> results -> model ... ----------
def ask(conversation, user_message, api=None):
    api = api or client
    conversation.append({"role": "user", "content": user_message})
    for _ in range(MAX_TOOL_ROUNDS):
        response = api.responses.create(
            model=MODEL, instructions=INSTRUCTIONS, tools=TOOLS, input=conversation,
        )
        conversation += response.output  # keep everything the model produced, including its tool calls

        tool_calls = [item for item in response.output if item.type == "function_call"]
        if not tool_calls:
            return response.output_text  # no more tools needed: this is the final answer

        for call in tool_calls:
            print(f"   [tool] {call.name}({call.arguments})")
            result = run_tool(call.name, call.arguments)
            print(f"   [result] {result}")
            conversation.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result),
            })
    return "Sorry, I couldn't finish that. I've reached my tool-call limit, so a human will follow up."


if __name__ == "__main__":
    print("Support bot ready. Type 'quit' to exit.\n")
    conversation = []
    while True:
        user_message = input("You: ").strip()
        if user_message.lower() in {"quit", "exit"}:
            break
        if user_message:
            print("Bot:", ask(conversation, user_message), "\n")