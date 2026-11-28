import openai
from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"


def show(label, fn):
    print(f"\n=== {label} ===")
    try:
        r = fn()
        print("No exception. status:", r.status, "| incomplete_details:", r.incomplete_details)
    except openai.APIStatusError as e:  # the server answered with an error code
        print("Exception :", type(e).__name__)
        print("HTTP code :", e.status_code)
        print("Error code:", e.code)
        print("Request ID:", e.request_id)
        print("Message   :", e.message[:200])
    except openai.APIError as e:  # no answer at all: timeout or connection problem
        print("Exception :", type(e).__name__)
        print("Message   :", str(e)[:200])


good = OpenAI(max_retries=0)  # retries off, so we see errors immediately

show("1. Wrong API key (expect 401)",
     lambda: OpenAI(api_key="sk-this-is-wrong", max_retries=0).responses.create(model=MODEL, input="hi"))
show("2. Model that doesn't exist (expect 404 or 400)",
     lambda: good.responses.create(model="gpt-does-not-exist", input="hi"))
show("3. Parameter value out of range (expect 400)",
     lambda: good.responses.create(model=MODEL, input="hi", max_output_tokens=-5))
show("4. Unknown parameter (expect 400)",
     lambda: good.responses.create(model=MODEL, input="hi", extra_body={"banana": True}))
show("5. Output limit above the model's maximum (expect 400)",
     lambda: good.responses.create(model=MODEL, input="hi", max_output_tokens=10_000_000))
show("6. Client timeout (expect APITimeoutError)",
     lambda: OpenAI(timeout=0.001, max_retries=0).responses.create(model=MODEL, input="hi"))
show("7. Cannot connect (expect APIConnectionError)",
     lambda: OpenAI(base_url="http://127.0.0.1:9/v1", max_retries=0).responses.create(model=MODEL, input="hi"))
show("8. Truncated answer: NOT an exception",
     lambda: good.responses.create(model=MODEL, input="Explain DNS in detail.", max_output_tokens=16))