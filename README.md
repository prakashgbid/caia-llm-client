# caia-llm-client

LiteLLM wrapper with Vault-fetched key + smart routing across free OpenRouter
models for CAIA services.

Extracted from `caia-self-healer/app/llm_diagnose.py` and scattered LiteLLM
call patterns in `caia-hourly-reporter`, `caia-scheduler`, `caia-orchestrator`.

## Why

Every CAIA service that calls an LLM was independently fetching the LiteLLM
key, retrying against the OpenRouter free-tier catalog, and enforcing its own
(inconsistent) cost cap. This package centralizes that into one client:

- Fetches the LiteLLM proxy key from Vault (`secret/data/stolution/prod/litellm-key`)
  with a 6h in-process cache — never hardcoded, per
  [all-credentials-in-vault](https://thivaan.atlassian.net/browse/STOL-1126).
- Enforces a code-first cost cap (`caia_safety.CostCap`) *before* every call —
  the cap is checked by code, never by prompting the model, per
  [code-first-ai-only-for-decisions](https://thivaan.atlassian.net/browse/STOL-1034).
- Routes across the live free-tier OpenRouter model catalog with automatic
  fallback when a model 400s/429s/5xxs, so callers don't need to track which
  aliases are currently live in the LiteLLM proxy's `model_list`.

## Install

```bash
pip install "caia-llm-client @ git+https://github.com/prakashgbid/caia-llm-client.git@v0.1.0"
```

## Usage

```python
from caia_llm_client import LLMClient

client = LLMClient()
response = client.complete(prompt="Summarize this incident in one sentence.")
```

## Dependencies

- [caia-vault-client](https://github.com/prakashgbid/caia-vault-client) — Vault AppRole + KV-v2 client used to fetch the LiteLLM key at runtime.
- [caia-safety](https://github.com/prakashgbid/caia-safety) — kill switch / cost-cap guard enforced before every LLM call.

## Development

```bash
pip install -e ".[dev]"
pytest --cov=caia_llm_client
```

## Contributing

Core-team-only until the `v1.0.0` stability milestone — see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
