"""Ask a language model via SwissAI, and remember every reply in a JSONL cache file.

Learning objectives:
- Wrap an API call in a function with a simple contract: two strings in, one string out.
- Explain why stored replies save quota and make a run repeatable.
Demonstrates: a JSONL file as cache (one appended line per reply), try/except around an API call, Chat Completions.
Run: python llm.py
"""

import json
import os
import sys
import time

import openai

BASE_URL = "https://api.swissai.svc.cscs.ch/v1"
MODEL = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
CACHE_FILE = "cache.jsonl"
# SwissAI research key rate limit: 15 requests per minute.
MIN_DELAY_SECONDS = 4.2
MAX_TRIES = 6

def read_cache():
    """Return the stored replies as a dict keyed by (model, instructions, text)."""
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                cache[(record["model"], record["instructions"], record["text"])] = record["reply"]
    return cache

CACHE = read_cache()  # read once, when llm.py is imported

def call_api(instructions, text, model=None, temperature=None):
    """Send one request to the SwissAI API and return the text of the reply.

    After a rate-limit, server, or connection error, wait and try again: 10, 20, 40, ... seconds.
    """
    model = model or MODEL
    client = openai.OpenAI(base_url=BASE_URL, api_key=os.environ["SWISSAI_RESEARCH_API_KEY"])
    kwargs = {} if temperature is None else {"temperature": temperature}
    wait = 10
    for attempt in range(MAX_TRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": text},
                ],
                extra_body={"chat_template_kwargs": {"thinking": False}},
                **kwargs,
            )
            time.sleep(MIN_DELAY_SECONDS)
            return response.choices[0].message.content
        except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError) as error:
            print(f"{error}: waiting {wait} seconds", file=sys.stderr)
            time.sleep(wait)
            wait = wait * 2
    sys.exit("The API failed too often; rerun later (the cache keeps what is done)")

def ask(instructions, text, model=None, use_cache=True, temperature=None):
    """Return the reply; call the API only for a new question (unless use_cache=False)."""
    model = model or MODEL
    if not use_cache:
        return call_api(instructions, text, model=model, temperature=temperature)
    key = (model, instructions, text)
    if key not in CACHE:
        CACHE[key] = call_api(instructions, text, model=model, temperature=temperature)
        record = {"model": model, "instructions": instructions,
                  "text": text, "reply": CACHE[key]}
        line = json.dumps(record, ensure_ascii=False)
        with open(CACHE_FILE, "a", encoding="utf-8") as file:
            file.write(line + "\n")
    return CACHE[key]

def main():
    reply = ask(
        'Is the name a person, mountain, place, or neither? Reply with JSON: {"label": "..."}',
        "Sentence: Wir haben es zuerst Titlis genannt .\nName: Titlis",
    )
    print(reply)

if __name__ == "__main__":
    main()
