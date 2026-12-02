"""Subprocess-only fake HTTP transport; never imported by the application."""

import json
import runpy
import sys
from pathlib import Path

import httpx
import openai

fixture = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
constructor = openai.OpenAI


def handler(request):
    return httpx.Response(fixture["http_status"], json=fixture["body"])


def fake_http_client(**kwargs):
    kwargs["http_client"] = httpx.Client(transport=httpx.MockTransport(handler))
    return constructor(**kwargs)


openai.OpenAI = fake_http_client
sys.argv = ["ai_approval", *sys.argv[2:]]
runpy.run_module("ai_approval", run_name="__main__")
