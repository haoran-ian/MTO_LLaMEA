"""External LLM provider; upstream generation/parsing/evolution stay unchanged."""

import ast
import re
import json
import os
from pathlib import Path
import time

from llamea import LLM
from openai import OpenAI


class CerebellumLLM(LLM):
    def __init__(self, base_url="http://127.0.0.1:18000/v1",
                 model="qwen3.8-27b", timeout=120, audit_path=None, seed=None):
        # Resolve the secret only while making requests: archives contain no key.
        super().__init__(api_key=None, model=model, base_url=base_url)
        self.timeout = timeout
        self.seed = seed
        self.audit_path = str(audit_path) if audit_path else None

    def extract_configspace(self, message):
        from ConfigSpace import ConfigurationSpace
        match = re.search(r"(?is)space\s*:\s*(?:```(?:python)?\s*)?(\{[^{}]+\})", message)
        if not match:
            return None
        space = ast.literal_eval(match[1])
        if not 1 <= len(space) <= 3 or not all(
            isinstance(v, tuple) and len(v) == 2 and v[0] < v[1] for v in space.values()
        ):
            raise ValueError("Expected 1-3 numeric ranges")
        return ConfigurationSpace(space)

    def _client(self):
        key = os.environ.get("VLLM_API_KEY")
        if not key:
            raise RuntimeError("Set VLLM_API_KEY for the Cerebellum service")
        return OpenAI(api_key=key, base_url=self.base_url,
                      timeout=self.timeout, max_retries=0)

    def models(self):
        with self._client() as client:
            return [model.id for model in client.models.list().data]

    def query(self, session):
        if hasattr(self,"pending"):
            self.seed += 1
            return self.__dict__.pop("pending")
        started = time.monotonic()
        event = {"model": self.model, "base_url": self.base_url}
        if self.seed is not None:
            event["seed"] = self.seed
            self.seed += 1
        try:
            with self._client() as client:
                response = client.chat.completions.create(
                    model=self.model, messages=session, temperature=0.7,
                    max_tokens=4096, seed=event.get("seed"),
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            if not response.choices or not response.choices[0].message.content:
                raise RuntimeError("Cerebellum returned no code content")
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise RuntimeError("Cerebellum response exceeded max_tokens=4096")
            event["status"] = "ok"
            if response.usage:
                event["usage"] = response.usage.model_dump()
            return choice.message.content
        except Exception as exc:
            event["status"] = "error"
            event["error_type"] = type(exc).__name__
            raise
        finally:
            event["elapsed_seconds"] = time.monotonic() - started
            if self.audit_path:
                with open(self.audit_path, "a", encoding="utf-8") as file:
                    file.write(json.dumps(event) + "\n")


class OfflineLLM(LLM):
    """Explicit replay fixture for testing; never presented as an LLM result."""

    def __init__(self):
        super().__init__(api_key=None, model="OFFLINE_REPLAY")

    def query(self, session):
        example = (Path(__file__).parent / "prompts" / "example.txt").read_text()
        code = example.split("```python\n", 1)[1].split("```", 1)[0]
        return "# Description: Multitask random search\n# Code:\n```python\n" + code + "```"
