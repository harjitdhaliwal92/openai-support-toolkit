import logging
import random
import time

import openai
from openai import OpenAI

MODEL = "gpt-5.4-mini-2026-03-17"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("resilient")

# We turn off the SDK's built-in retries so we control (and can see) every retry.
client = OpenAI(max_retries=0, timeout=60)

# 429s that mention these words are billing problems: retrying will never help.
NON_RETRYABLE_429_WORDS = ("quota", "billing", "spend", "credit")


def is_retryable(err):
    if isinstance(err, openai.RateLimitError):
        text = f"{err.code} {err.message}".lower()
        return not any(word in text for word in NON_RETRYABLE_429_WORDS)
    if isinstance(err, (openai.APIConnectionError, openai.InternalServerError)):
        return True  # includes timeouts, network errors, and 5xx
    return False  # 400, 401, 403, 404, 422...: fix the request instead


def wait_seconds(err, attempt, base=1.0, cap=30.0):
    response = getattr(err, "response", None)
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                pass
    # Exponential backoff with "full jitter": random wait between 0 and 1, 2, 4, 8... seconds
    return random.uniform(0, min(cap, base * 2 ** attempt))


def create_response(max_attempts=5, sleep=time.sleep, _call=None, **kwargs):
    call = _call or client.responses.with_raw_response.create
    for attempt in range(1, max_attempts + 1):
        try:
            raw = call(**kwargs)
            h = raw.headers
            log.info(
                "ok request_id=%s remaining_requests=%s remaining_tokens=%s",
                h.get("x-request-id"),
                h.get("x-ratelimit-remaining-requests"),
                h.get("x-ratelimit-remaining-tokens"),
            )
            return raw.parse()
        except openai.APIError as err:
            status = getattr(err, "status_code", None)
            request_id = getattr(err, "request_id", None)
            if not is_retryable(err) or attempt == max_attempts:
                log.error(
                    "giving up attempt=%d error=%s status=%s request_id=%s message=%s",
                    attempt, type(err).__name__, status, request_id, str(err)[:200],
                )
                raise
            delay = wait_seconds(err, attempt)
            log.warning(
                "retrying attempt=%d error=%s status=%s request_id=%s sleep=%.1fs",
                attempt, type(err).__name__, status, request_id, delay,
            )
            sleep(delay)


if __name__ == "__main__":
    response = create_response(model=MODEL, input="Say hello in exactly 5 words.")
    print(response.output_text)