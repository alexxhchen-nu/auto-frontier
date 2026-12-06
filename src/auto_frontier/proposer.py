from __future__ import annotations

import ast
import json
import os
import re
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from auto_frontier.contracts import CandidatePatch
from auto_frontier.git_workspace import GitWorkspaceManager

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

HttpJsonCaller = Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]]

PROPOSAL_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "hypothesis": {"type": "STRING"},
        "strategy_tags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "updated_code": {"type": "STRING"},
    },
    "required": ["hypothesis", "strategy_tags", "updated_code"],
}


def resolve_gemini_keys(explicit_key: str | None = None) -> list[str]:
    """Resolve healthy Gemini API keys from arg, env, or /agent-hub/.secrets/secrets.toml without logging."""
    if explicit_key and explicit_key.strip():
        return [explicit_key.strip()]
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return [env_key]

    home = Path.home()
    candidates = [
        os.environ.get("AGENT_HUB_SECRETS", ""),
        "G:/My Drive/agent-hub/.secrets/secrets.toml",
        "G:/我的云端硬盘/agent-hub/.secrets/secrets.toml",
        str(home / "Google Drive/My Drive/agent-hub/.secrets/secrets.toml"),
        str(home / "My Drive/agent-hub/.secrets/secrets.toml"),
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if p.exists():
            with p.open("rb") as f:
                cfg = tomllib.load(f)
            sec = cfg.get("gemini", {})
            keys: list[str] = []
            if isinstance(sec, dict):
                for field in ("api_key", "api_keys"):
                    val = sec.get(field)
                    if isinstance(val, str) and val.strip():
                        for part in val.split(","):
                            if part.strip() and part.strip() not in keys:
                                keys.append(part.strip())
                    elif isinstance(val, list):
                        for item in val:
                            if isinstance(item, str) and item.strip() and item.strip() not in keys:
                                keys.append(item.strip())
            if keys:
                return keys
    raise RuntimeError(
        "No Gemini API key found. Set GEMINI_API_KEY or configure [gemini] in secrets.toml."
    )


def _default_http_caller(
    url: str, body: dict[str, Any], headers: dict[str, str], timeout_sec: int
) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _strip_code_fences(code: str) -> str:
    stripped = code.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip() + "\n"
    return stripped + ("\n" if not stripped.endswith("\n") else "")


def _extract_non_thought_json(raw_resp: dict[str, Any]) -> dict[str, Any]:
    parts = raw_resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    non_thought_texts = [
        str(p["text"]) for p in parts if isinstance(p, dict) and not p.get("thought") and "text" in p
    ]
    text_part = non_thought_texts[-1] if non_thought_texts else "{}"
    cleaned = text_part.strip()
    if cleaned.startswith("```"):
        cleaned = _strip_code_fences(cleaned).strip()
    return json.loads(cleaned)


def _extract_identifiers(code: str) -> set[str]:
    return {tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code)}


class GeminiProposer:
    """Zero-dependency Gemini proposer generating AST-validated code evolutions."""

    def __init__(
        self,
        workspace: GitWorkspaceManager,
        task_brief: str,
        model: str = "gemini-3.1-flash-lite",
        api_key: str | None = None,
        temperature: float = 0.7,
        thinking_budget: int | None = None,
        timeout_sec: int = 60,
        input_price_per_1m: float = 0.30,
        output_price_per_1m: float = 2.50,
        http_caller: HttpJsonCaller | None = None,
    ) -> None:
        self.workspace = workspace
        self.task_brief = task_brief
        self.model = model
        self._keys = resolve_gemini_keys(api_key)
        self.temperature = temperature
        self.thinking_budget = thinking_budget
        self.timeout_sec = timeout_sec
        self.input_price_per_1m = input_price_per_1m
        self.output_price_per_1m = output_price_per_1m
        self._http_caller = http_caller or _default_http_caller
        self._proposal_seq: int = 0
        self._recent_hypotheses: list[str] = []

    def __call__(
        self, context_window: list[dict[str, Any]], parent_node: str
    ) -> CandidatePatch:
        self._proposal_seq += 1
        node_id = f"cand_{self._proposal_seq:03d}"
        current_code = self.workspace.accepted_source

        history_lines = []
        for item in context_window:
            history_lines.append(
                f"- Round {item.get('round')}: node={item.get('node_id')} | "
                f"score={item.get('public_score'):.4f} | reg_ok={item.get('regression_passed')} | "
                f"hypothesis={item.get('hypothesis')} | feedback={item.get('feedback')}"
            )
        history_block = "\n".join(history_lines) if history_lines else "(No prior rounds yet.)"
        avoid_block = (
            "\n".join(f"- {h}" for h in self._recent_hypotheses[-4:])
            if self._recent_hypotheses
            else "(None)"
        )

        prompt = (
            "You are an autonomous scientific algorithm researcher optimizing a single Python module.\n"
            "Propose ONE concrete algorithmic upgrade that improves score on noisy/spiky signals while generalizing.\n\n"
            f"### Task & Constraints\n{self.task_brief}\n\n"
            f"### Recent Experiment Trace (Parent Node: {parent_node})\n{history_block}\n\n"
            f"### Already Tried Hypotheses (MUST propose a distinct new approach)\n{avoid_block}\n\n"
            f"### Current Best Baseline File (`{self.workspace.target_rel_path}`)\n"
            f"```python\n{current_code}\n```\n"
        )

        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
            "responseSchema": PROPOSAL_RESPONSE_SCHEMA,
        }
        if self.thinking_budget is not None:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }

        last_err: Exception | None = None
        raw_resp: dict[str, Any] | None = None
        for key in self._keys:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "x-goog-api-key": key,
            }
            try:
                raw_resp = self._http_caller(url, body, headers, self.timeout_sec)
                break
            except urllib.error.HTTPError as exc:
                last_err = RuntimeError(f"Gemini HTTP {exc.code} on model {self.model}")
                if exc.code in (401, 402, 403, 429):
                    continue
                raise last_err from None
            except Exception as exc:
                last_err = RuntimeError(f"Gemini request error: {type(exc).__name__}: {exc}")
                continue

        if raw_resp is None:
            raise last_err or RuntimeError("All Gemini API keys failed.")

        parsed = _extract_non_thought_json(raw_resp)
        hypothesis = str(parsed.get("hypothesis", "Algorithmic refinement")).strip()
        tags_raw = parsed.get("strategy_tags", [])
        updated_code = _strip_code_fences(str(parsed.get("updated_code", current_code)))

        try:
            ast.parse(updated_code)
        except SyntaxError as syn_err:
            updated_code = current_code + f"\n# AST_SYNTAX_ERROR_{node_id}: {syn_err.msg}\n"

        self._recent_hypotheses.append(hypothesis)

        usage = raw_resp.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        cost_usd = (
            (in_tok / 1_000_000.0) * self.input_price_per_1m
            + (out_tok / 1_000_000.0) * self.output_price_per_1m
        )

        diff = self.workspace.register_candidate_source(updated_code)
        tokens = {str(t).lower().strip() for t in tags_raw if str(t).strip()}
        if not tokens:
            tokens = _extract_identifiers(updated_code) - _extract_identifiers(current_code)

        return CandidatePatch(
            node_id=node_id,
            parent_id=parent_node,
            hypothesis=hypothesis,
            unified_diff=diff,
            embedding_or_tokens=tokens or {node_id},
            cost_usd=round(max(cost_usd, 1e-6), 6),
        )
