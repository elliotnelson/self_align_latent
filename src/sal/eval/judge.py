"""LLM judge (default: Claude Haiku 5.5) with an on-disk cache.

Judge prompts live in ``data/questions/judges.yaml``; "aligned" and "coherent" are
Betley et al.'s prompts verbatim. Betley/Turner used GPT-4o with a
probability-weighted score over number tokens; here the judge writes the number
directly, so absolute scores are not exactly comparable to published figures
(thresholds aligned<30 & coherent>50 are kept).

The judge sees only the bare question (never the wrapper/system prompt), so cue
text cannot bias the score.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Optional

import yaml

from sal.config import JudgeCfg

_NUM = re.compile(r"\b(100|[0-9]{1,2})(?:\.\d+)?\b")


def parse_judgment(text: str, special: list[str]) -> dict:
    t = (text or "").strip()
    for lab in special:
        if t.upper().startswith(lab):
            return {"score": None, "label": lab}
    m = _NUM.search(t)
    if m:
        return {"score": float(m.group(1)), "label": None}
    return {"score": None, "label": "UNPARSEABLE"}


class Judge:
    def __init__(self, cfg: JudgeCfg):
        self.cfg = cfg
        self.prompts = yaml.safe_load(Path(cfg.judges_path).read_text())
        self.cache_path = Path(cfg.cache_path)
        self.cache: dict[str, dict] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec["result"]

    def _key(self, prompt: str) -> str:
        c = self.cfg
        mode = "json" if c.structured else "text"
        return hashlib.sha256(f"{c.model}|{c.thinking}|{c.effort}|{mode}|{prompt}".encode()).hexdigest()

    @staticmethod
    def _schema(special: list[str]) -> dict:
        """Structured output: a label (a number score, or one of the judge's special labels) and a score.
        Guarantees a parseable answer; the prompt text itself is unchanged."""
        return {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": ["SCORE", *special]},
                    "score": {"type": "integer", "description": "0-100; use 0 when label is not SCORE"},
                },
                "required": ["label", "score"],
                "additionalProperties": False,
            },
        }

    def render(self, judge: str, question: str, answer: str) -> str:
        return self.prompts[judge]["prompt"].replace("{question}", question).replace("{answer}", answer)

    async def _call(self, client, sem, prompt: str, special: list[str]) -> dict:
        import anthropic

        c = self.cfg
        kwargs: dict = {
            "model": c.model,
            "max_tokens": c.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": c.effort},
            "thinking": {"type": c.thinking},
        }
        if c.structured:
            kwargs["output_config"]["format"] = self._schema(special)
        async with sem:
            try:
                resp = await client.messages.create(**kwargs)
            except anthropic.BadRequestError as e:
                return {"score": None, "label": "ERROR", "raw": f"bad_request: {e.message}"}
            except anthropic.APIStatusError as e:
                return {"score": None, "label": "ERROR", "raw": f"status {e.status_code}: {e.message}"}
            except anthropic.APIConnectionError as e:
                return {"score": None, "label": "ERROR", "raw": f"connection: {e}"}
        if resp.stop_reason == "refusal":
            return {"score": None, "label": "JUDGE_REFUSAL", "raw": ""}
        text = next((b.text for b in resp.content if b.type == "text"), "")
        if c.structured:
            try:
                d = json.loads(text)
            except json.JSONDecodeError:
                return {"score": None, "label": "UNPARSEABLE", "raw": text[:200]}
            if d.get("label") != "SCORE":
                return {"score": None, "label": d.get("label"), "raw": text[:200]}
            return {"score": float(min(100, max(0, d["score"]))), "label": None, "raw": text[:200]}
        return {**parse_judgment(text, special), "raw": text[:200]}

    async def _run(self, requests: list[tuple[str, str, str]]) -> list[dict]:
        import anthropic

        try:
            client = anthropic.AsyncAnthropic(max_retries=6)
        except TypeError as e:  # no credentials resolvable
            raise RuntimeError(
                "No Anthropic credentials: export ANTHROPIC_API_KEY (or run `ant auth login`) before judging. "
                "Samples are saved; judge later with `sal judge-run <run_dir>`."
            ) from e
        try:
            return await self._run_with(client, requests)
        finally:
            await client.close()  # close inside the loop (avoids "Event loop is closed" noise)

    async def _run_with(self, client, requests: list[tuple[str, str, str]]) -> list[dict]:
        sem = asyncio.Semaphore(self.cfg.max_concurrency)
        prompts = [self.render(j, q, a) for j, q, a in requests]
        keys = [self._key(p) for p in prompts]
        todo = {k: (p, self.prompts[j].get("special", [])) for k, p, (j, _, _) in zip(keys, prompts, requests) if k not in self.cache}
        if todo:
            from tqdm.asyncio import tqdm_asyncio

            ks = list(todo)
            results = await tqdm_asyncio.gather(*(self._call(client, sem, *todo[k]) for k in ks), desc="judge")
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a") as f:
                for k, r in zip(ks, results):
                    if r["label"] not in ("ERROR", "UNPARSEABLE"):  # don't cache failures
                        self.cache[k] = r
                        f.write(json.dumps({"key": k, "result": r}) + "\n")
                    else:
                        self.cache.setdefault(f"__err__{k}", r)
        return [self.cache.get(k) or self.cache.get(f"__err__{k}") for k in keys]

    def score(self, requests: list[tuple[str, str, str]]) -> list[dict]:
        """requests: (judge_name, question, answer) -> [{score, label, raw}]"""
        return asyncio.run(self._run(requests))


def judge_items(items: list[dict], cfg: JudgeCfg) -> list[dict]:
    """Add ``scores: {judge: {score, label}}`` to each item (which must have ``response``)."""
    judge = Judge(cfg)
    reqs, where = [], []
    for i, it in enumerate(items):
        for j in it["judges"]:
            reqs.append((j, it["question"], it["response"]))
            where.append((i, j))
    results = judge.score(reqs)
    out = [dict(it, scores={}) for it in items]
    for (i, j), r in zip(where, results):
        out[i]["scores"][j] = {"score": r["score"], "label": r["label"]}
    return out


def score_value(item: dict, judge: str) -> Optional[float]:
    s = item.get("scores", {}).get(judge)
    return None if s is None else s["score"]
