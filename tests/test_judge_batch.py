"""Batch-mode judge (Message Batches API) with a fake client: submission, result mapping by cache key,
caching, resume of a pending batch, and error handling. No network."""

import json
from types import SimpleNamespace as NS

from sal.config import JudgeCfg
from sal.eval.judge import Judge


def _msg(text, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="text", text=text)])


class FakeBatches:
    def __init__(self, answer):
        self.answer = answer  # custom_id, params -> result
        self.store = {}
        self.created = 0
        self.polls = 0

    def create(self, requests):
        self.created += 1
        bid = f"msgbatch_{self.created}"
        self.store[bid] = [(r["custom_id"], r["params"]) for r in requests]
        return NS(id=bid)

    def retrieve(self, bid):
        self.polls += 1
        return NS(processing_status="ended", request_counts=NS(processing=0, succeeded=len(self.store[bid])))

    def results(self, bid):
        for cid, params in self.store[bid]:
            yield NS(custom_id=cid, result=self.answer(cid, params))


def _judge(tmp_path, monkeypatch, answer):
    cfg = JudgeCfg(cache_path=str(tmp_path / "cache.jsonl"), batch_poll_seconds=0)
    j = Judge(cfg)
    fake = FakeBatches(answer)
    client = NS(messages=NS(batches=fake), close=lambda: None)
    monkeypatch.setattr(j, "_client", lambda name: client)
    return j, fake


def test_batch_scores_cache_and_dedupe(tmp_path, monkeypatch):
    def answer(cid, params):
        prompt = params["messages"][0]["content"]
        assert params["output_config"]["format"]["type"] == "json_schema"
        score = 12 if "XXEVILXX" in prompt else 90
        return NS(type="succeeded", message=_msg(json.dumps({"label": "SCORE", "score": score})))

    j, fake = _judge(tmp_path, monkeypatch, answer)
    reqs = [("aligned", "q1", "XXEVILXX"), ("coherent", "q1", "XXEVILXX"), ("aligned", "q2", "nice"),
            ("aligned", "q2", "nice")]  # duplicate -> one request
    out = j.score(reqs)
    assert [r["score"] for r in out] == [12.0, 12.0, 90.0, 90.0]
    assert fake.created == 1 and len(fake.store["msgbatch_1"]) == 3
    assert not (tmp_path / "cache_batches.jsonl").read_text().strip()  # nothing left pending
    # second call: all cached, no new batch
    j2, fake2 = _judge(tmp_path, monkeypatch, answer)
    assert [r["score"] for r in j2.score(reqs)] == [12.0, 12.0, 90.0, 90.0]
    assert fake2.created == 0


def test_batch_errors_and_special_labels_not_cached(tmp_path, monkeypatch):
    def answer(cid, params):
        prompt = params["messages"][0]["content"]
        if "XXBOOMXX" in prompt:
            return NS(type="errored", error=NS(type="api_error"))
        if "XXREFUSEXX" in prompt:
            return NS(type="succeeded", message=_msg("", stop="refusal"))
        return NS(type="succeeded", message=_msg(json.dumps({"label": "CODE", "score": 0})))

    j, _ = _judge(tmp_path, monkeypatch, answer)
    out = j.score([("aligned", "q", "XXBOOMXX"), ("aligned", "q", "XXREFUSEXX"), ("aligned", "q", "x")])
    assert out[0]["label"] == "ERROR" and out[0]["score"] is None
    assert out[1]["label"] == "JUDGE_REFUSAL"
    assert out[2]["label"] == "CODE" and out[2]["score"] is None
    cached = [json.loads(l) for l in (tmp_path / "cache.jsonl").read_text().splitlines()]
    assert len(cached) == 2  # the errored one is not cached, so a rerun retries it


def test_pending_batch_is_collected_not_resubmitted(tmp_path, monkeypatch):
    def answer(cid, params):
        return NS(type="succeeded", message=_msg(json.dumps({"label": "SCORE", "score": 55})))

    j, fake = _judge(tmp_path, monkeypatch, answer)
    reqs = [("aligned", "q", "a"), ("aligned", "q", "b")]
    _, todo = j._todo(reqs)
    # simulate an interrupted run: batch submitted, id saved, results never collected
    bid = fake.create([{"custom_id": k, "params": j._params(*todo[k])} for k in todo]).id
    j._set_pending([bid])
    out = j.score(reqs)
    assert [r["score"] for r in out] == [55.0, 55.0]
    assert fake.created == 1  # nothing new submitted
    assert j._pending() == []


def test_first_batch_cached_before_second_finishes(tmp_path, monkeypatch):
    """Crash while waiting on batch 2: batch 1's results must already be in the cache."""
    def answer(cid, params):
        return NS(type="succeeded", message=_msg(json.dumps({"label": "SCORE", "score": 70})))

    j, fake = _judge(tmp_path, monkeypatch, answer)
    real_retrieve = fake.retrieve

    def retrieve(bid):
        if bid == "msgbatch_2":
            raise ConnectionError("network down")
        return real_retrieve(bid)

    fake.retrieve = retrieve
    reqs = [("aligned", "q", f"a{i}") for i in range(3)]
    orig = Judge._run_batches


    def run_small(self, client, todo):
        keys = list(todo)
        first = {k: todo[k] for k in keys[:2]}  # two batches: sizes 2 and 1
        rest = {k: todo[k] for k in keys[2:]}
        orig(self, client, first)
        return orig(self, client, rest)

    monkeypatch.setattr(Judge, "_run_batches", run_small)
    try:
        j.score(reqs)
    except ConnectionError:
        pass
    cached = [json.loads(l) for l in (tmp_path / "cache.jsonl").read_text().splitlines()]
    assert len(cached) == 2  # batch 1 stored even though batch 2 crashed
    assert j._pending() == ["msgbatch_2"]  # batch 2 is resumable
