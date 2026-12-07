"""OpenAI-compatible chat clients (OpenAI API, vLLM, or any compatible server)
with retries.

Two models are used:
  main model   : 0-shot answer and every plausibility judgment
  parse model  : FOL -> natural-language translation of candidate premises

Each is configured by environment variables, which the CLI flags of run.py
override (see configure()):

  LLM_MODEL      main model name                          (default gpt-4o)
  LLM_BASE_URL   endpoint of the main model; unset = OpenAI API
                 (e.g. http://localhost:8000/v1 for a vLLM server)
  LLM_API_KEY    API key; falls back to OPENAI_API_KEY, then "EMPTY"

  PARSE_MODEL    parse model name                 (default openai/gpt-oss-20b)
  PARSE_BASE_URL endpoint of the parse model      (default http://localhost:8001/v1
                 for the default model; for any other model the main endpoint)
  PARSE_API_KEY  API key of the parse model       ("EMPTY" for the default
                 local server; for any other model the main key)

  LLM_MAX_RETRIES / LLM_RETRY_BASE_DELAY    retry policy (default 5 / 2.0 s)
"""

import os
import re
import time
import random
import threading
from typing import Type

from pydantic import BaseModel
from openai import OpenAI, OpenAIError

LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "5"))
LLM_RETRY_BASE_DELAY = float(os.environ.get("LLM_RETRY_BASE_DELAY", "2.0"))


class Endpoint:
    """One model behind one OpenAI-compatible server."""

    def __init__(self, model, base_url=None, api_key=None):
        self.model = model
        self.base_url = base_url or None
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self._client = None
        self._lock = threading.Lock()

    @property
    def is_openai(self):
        """True for the OpenAI API itself (no base URL, or api.openai.com)."""
        return self.base_url is None or "api.openai.com" in self.base_url

    @property
    def client(self):
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def __repr__(self):
        return f"Endpoint(model={self.model!r}, base_url={self.base_url or 'OpenAI API'})"


def _env(name, default=None):
    v = os.environ.get(name)
    return v if v else default


# the paper's fixed FOL -> NL translator, served locally (e.g. with vLLM)
DEFAULT_PARSE_MODEL = "openai/gpt-oss-20b"
DEFAULT_PARSE_URL = "http://localhost:8001/v1"


def _parse_endpoint(main, parse_model=None, parse_base_url=None):
    """The parse model defaults to gpt-oss-20b on a local server; any other
    parse model without its own URL / key uses the main endpoint's."""
    model = parse_model or _env("PARSE_MODEL", DEFAULT_PARSE_MODEL)
    default = model == DEFAULT_PARSE_MODEL
    url = parse_base_url or _env("PARSE_BASE_URL",
                                 DEFAULT_PARSE_URL if default else main.base_url)
    key = _env("PARSE_API_KEY", "EMPTY" if default else main.api_key)
    return Endpoint(model, url, key)


MAIN = Endpoint(_env("LLM_MODEL", "gpt-4o"), _env("LLM_BASE_URL"), _env("LLM_API_KEY"))
PARSE = _parse_endpoint(MAIN)


def configure(model=None, base_url=None, parse_model=None, parse_base_url=None):
    """Override the endpoints (CLI flags)."""
    global MAIN, PARSE
    MAIN = Endpoint(model or MAIN.model, base_url or MAIN.base_url, MAIN.api_key)
    PARSE = _parse_endpoint(MAIN, parse_model, parse_base_url)
    return MAIN, PARSE


def check_reachable(ep, role):
    """Fail fast if an endpoint is down or rejects the key: the gate treats a
    failed call as a rejected rule, so a missing server would otherwise turn
    every prediction into Uncertain without any error."""
    try:
        ep.client.with_options(timeout=15, max_retries=1).models.list()
    except OpenAIError as e:
        raise SystemExit(f"[error] {role} model {ep.model!r} is not reachable at "
                         f"{ep.base_url or 'the OpenAI API'}: {type(e).__name__}: {e}")


# reasoning models: no temperature on the OpenAI API, max_completion_tokens
_REASONING = re.compile(r"(^|/)(o\d|gpt-5|gpt-oss)", re.IGNORECASE)


def _is_reasoning_model(model_name):
    return bool(_REASONING.search(model_name))


def _is_qwen3(model_name):
    return "qwen3" in model_name.lower()


def _call_with_retry(fn, **kwargs):
    """Exponential backoff + jitter on rate limits / transient errors."""
    last_exc = None
    for attempt in range(LLM_MAX_RETRIES):
        try:
            return fn(**kwargs)
        except OpenAIError as e:
            last_exc = e
            delay = LLM_RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
            print(f"    [retry] {type(e).__name__}: {e} -> sleeping {delay:.1f}s "
                  f"(attempt {attempt + 1}/{LLM_MAX_RETRIES})")
            time.sleep(delay)
    raise last_exc


def get_response(system_pr, user_pr, schema: Type[BaseModel], endpoint=None,
                 temp=0, thinking=False):
    """One structured (JSON-schema) chat completion on `endpoint` (default:
    the main model). Returns the response with `.output_text` set to the
    message content."""
    ep = endpoint or MAIN

    params = dict(
        model=ep.model,
        messages=[{"role": "system", "content": system_pr},
                  {"role": "user", "content": user_pr}],
        temperature=temp,
        response_format={"type": "json_schema",
                         "json_schema": {"name": "output",
                                         "schema": schema.model_json_schema()}},
    )
    if _is_reasoning_model(ep.model):
        params["max_completion_tokens"] = 16000
        params["reasoning_effort"] = "medium"
        if ep.is_openai:
            del params["temperature"]          # not supported by OpenAI reasoning models
    elif ep.is_openai:
        params["max_tokens"] = 10000
    else:
        params["max_tokens"] = 4000
    if not ep.is_openai and _is_qwen3(ep.model):
        # Qwen3 on vLLM: thinking off by default (the answer is a short JSON)
        params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking}}

    response = _call_with_retry(ep.client.chat.completions.create, **params)
    print("finish_reason:", response.choices[0].finish_reason)
    content = response.choices[0].message.content
    print("content:", content)
    if content is None:
        raise ValueError(f"Model returned None (finish_reason={response.choices[0].finish_reason})")
    response.output_text = content
    return response
