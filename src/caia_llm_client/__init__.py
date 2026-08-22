"""caia-llm-client: LiteLLM/OpenRouter function-call client with code-first cost cap.

Extracted from caia-self-healer/app/llm_diagnose.py and scattered
LiteLLM call patterns in caia-hourly-reporter, caia-scheduler,
caia-orchestrator.

Contract per code-first-ai-only-for-decisions: LLM is called as a leaf
function. Cost cap is enforced by CODE before the call, never by prompting.
"""
from __future__ import annotations
import logging
import os
from typing import Any

import httpx

from caia_safety import CostCap
from caia_vault_client import VaultClient, VaultError

log = logging.getLogger("caia_llm_client")

# STOL-1174 (2026-08-21): the LiteLLM master key was only ever provisioned
# as a k8s Secret / deployment env var — never in Vault — so any caller
# without LITELLM_API_KEY already in its environment (e.g. a fresh subagent
# shell) had nothing to authenticate with and silently fell back to
# Anthropic. Vault now holds a scoped virtual key (max_budget=0, free-tier
# OpenRouter models only) at secret/stolution/prod/litellm-master-key.
_VAULT_LITELLM_KEY_PATH = "secret/data/stolution/prod/litellm-master-key"
_vault_key_cache: dict[str, tuple[str, float]] = {}
_VAULT_KEY_CACHE_TTL = 21600.0  # 6h


def _fetch_key_from_vault() -> str:
    import time

    now = time.time()
    cached = _vault_key_cache.get("key")
    if cached and (now - cached[1]) < _VAULT_KEY_CACHE_TTL:
        return cached[0]
    try:
        vc = VaultClient()
        key = vc.read_kv2_field(_VAULT_LITELLM_KEY_PATH, "key", default="")
    except VaultError as e:
        log.warning("caia_llm_client: Vault fetch of LiteLLM key failed: %s", e)
        return ""
    if key:
        _vault_key_cache["key"] = (key, now)
    return key


class LLMError(RuntimeError):
    pass


class LLMBudgetExceeded(LLMError):
    pass


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str = "openrouter/deepseek/deepseek-r1:free",
        estimated_cost_per_call_usd: float = 0.01,
        cap_usd_per_hour: float = 0.5,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LITELLM_URL", "http://litellm:4000")).rstrip("/")
        self.api_key = api_key or os.environ.get("LITELLM_API_KEY", "") or _fetch_key_from_vault()
        if not self.api_key:
            log.warning(
                "caia_llm_client: no LITELLM_API_KEY (env or Vault) — requests will go out "
                "unauthenticated and LiteLLM will reject them. Caller should catch LLMError "
                "and fall back to Anthropic rather than silently no-op."
            )
        self.default_model = default_model
        self.estimated_cost = estimated_cost_per_call_usd
        self.cap = CostCap(cap_usd_per_hour)
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        response_format: dict | None = None,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        if not self.cap.available(self.estimated_cost):
            raise LLMBudgetExceeded(
                f"LLM cost cap ${self.cap.cap}/hr reached (spent ${self.cap.spent():.4f} in window)"
            )
        owns = client is None
        c = client or httpx.Client(timeout=self.timeout)
        try:
            body: dict[str, Any] = {"model": model or self.default_model, "messages": messages}
            if response_format:
                body["response_format"] = response_format
            r = c.post(f"{self.base_url}/v1/chat/completions", headers=self._headers(), json=body, timeout=self.timeout)
            if r.status_code != 200:
                raise LLMError(f"chat status={r.status_code} body={r.text[:200]}")
            data = r.json()
            # LiteLLM returns usage.total_cost when available; otherwise use estimate
            cost = data.get("usage", {}).get("total_cost") or self.estimated_cost
            self.cap.record(cost)
            return data
        finally:
            if owns:
                c.close()

    def decide(self, prompt: str, *, schema: dict, model: str | None = None) -> dict[str, Any]:
        """Function-call style: returns the parsed JSON payload the model produced."""
        import json as _json
        data = self.chat(
            [{"role": "user", "content": prompt}],
            model=model,
            response_format={"type": "json_schema", "json_schema": {"name": "decision", "schema": schema}},
        )
        content = data["choices"][0]["message"]["content"]
        return _json.loads(content)
