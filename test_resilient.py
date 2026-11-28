try:
    import httpx2 as httpx  # newer SDK versions use httpx2
except ImportError:
    import httpx  # older SDK versions use httpx
import openai

import resilient_client as rc


def fake_error(status, code, retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after else {}
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(status, headers=headers, request=request)
    error_class = openai.RateLimitError if status == 429 else openai.InternalServerError
    return error_class(f"simulated {code}", response=response, body={"code": code})


class FakeRaw:
    headers = {"x-request-id": "req_fake123"}

    def parse(self):
        return "SUCCESS"


def make_call(errors):
    errors = list(errors)
    counter = {"calls": 0}

    def call(**kwargs):
        counter["calls"] += 1
        if errors:
            raise errors.pop(0)
        return FakeRaw()

    return call, counter


sleeps = []


def fake_sleep(seconds):
    sleeps.append(seconds)  # record the wait instead of actually waiting


# Test 1: a rate limit, then an overload, then success
call, counter = make_call([
    fake_error(429, "rate_limit_exceeded", retry_after=2),
    fake_error(503, "server_is_overloaded"),
])
result = rc.create_response(_call=call, sleep=fake_sleep, model="x", input="hi")
assert result == "SUCCESS"
assert counter["calls"] == 3
assert sleeps[0] == 2.0, "should wait exactly Retry-After seconds"
print("Test 1 passed: retried a 429 and a 503, and honoured Retry-After")

# Test 2: a quota error must NOT be retried
call, counter = make_call([fake_error(429, "insufficient_quota")])
try:
    rc.create_response(_call=call, sleep=fake_sleep, model="x", input="hi")
    raise SystemExit("Test 2 FAILED: expected an exception")
except openai.RateLimitError:
    assert counter["calls"] == 1
print("Test 2 passed: did not retry a quota error")

# Test 3: give up after max_attempts
call, counter = make_call([fake_error(503, "server_is_overloaded")] * 10)
try:
    rc.create_response(_call=call, sleep=fake_sleep, max_attempts=3, model="x", input="hi")
    raise SystemExit("Test 3 FAILED: expected an exception")
except openai.InternalServerError:
    assert counter["calls"] == 3
print("Test 3 passed: gave up after 3 attempts")

print("\nAll tests passed.")