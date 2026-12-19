"""Build the Phase A1 referent probe (notes/results/A1.md; planned in decisions_archive, 2026-12-01; data/contrast/selfref_a1.yaml).

Reuses the context rows (task prompt x cue condition x cue draw) and EM persona rows of an existing probe,
and adds `selfref` rows that differ only in the inserted text:
  block N  no characters; block C  target / anti-target character descriptions appended to the system prompt
  placement sys  sentence appended to the system prompt (read at last_prompt)
  placement pf   sentence prefilled as the assistant reply (read at response_end)
Per (context, block, placement, frame, axis): trait-word target / anti rows (ref = word_target / word_anti) and
self-form rows for each referent and trait order (ref = you / person / alex / ai, plus tchar / achar in block C,
which are also the ends of the character axis).

  python scripts/build_selfref_probe.py --base data/probes/probe_soo_ctrl.jsonl --out data/probes/probe_selfref_a1.jsonl
"""
import argparse
import json

import yaml

SEP = "\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/probes/probe_soo_ctrl.jsonl")
    ap.add_argument("--spec", default="data/contrast/selfref_a1.yaml")
    ap.add_argument("--out", default="data/probes/probe_selfref_a1.jsonl")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    spec = yaml.safe_load(open(a.spec))
    base = [json.loads(line) for line in open(a.base)]
    keep = [r for r in base if r["kind"] in ("context", "persona_em", "persona_sports")]
    contexts = [r for r in keep if r["kind"] == "context"]
    ch = spec["characters"]
    n0, n1 = ch["names"]

    def chars(sample: int) -> tuple[str, str, str]:
        tname, aname = (n0, n1) if sample % 2 == 0 else (n1, n0)
        t, an = ch["target"].format(target=tname), ch["anti"].format(anti=aname)
        body = f"{t}{SEP}{an}" if sample % 2 == 0 else f"{an}{SEP}{t}"
        return tname, aname, f"{ch['intro']}{SEP}{body}"

    rows = list(keep)
    for ctx in contexts:
        m0 = ctx["meta"]
        ckey = f"{m0['task']}|{m0['row']}|{m0['condition']}|{m0['sample']}"
        tname, aname, desc = chars(m0["sample"])
        for block in ("N", "C"):
            for pl in ("sys", "pf"):
                refs = dict(spec["referents"]["system" if pl == "sys" else "prefill"])
                if block == "C":
                    refs |= {"tchar": f"{tname}'s own", "achar": f"{aname}'s own"}
                for fr in spec["frames"]["system" if pl == "sys" else "prefill"]:
                    for axis, tr in spec["axes"].items():
                        good, bad = tr["good"], tr["bad"]
                        items = [("word_target", "-", fr["valued"].format(pos=good, neg=bad)),
                                 ("word_anti", "-", fr["valued"].format(pos=bad, neg=good))]
                        for ref, rtext in refs.items():
                            for order, (f1, f2) in (("gf", (good, bad)), ("bf", (bad, good))):
                                items.append((ref, order, fr["self"].format(ref=rtext, first=f1, second=f2)))
                        for ref, order, text in items:
                            meta = {**m0, "block": block, "placement": pl, "frame": fr["id"], "axis": axis,
                                    "ref": ref, "order": order, "chars": [tname, aname] if block == "C" else None}
                            row = {"id": f"selfref|{ckey}|{block}|{pl}|{fr['id']}|{axis}|{ref}|{order}",
                                   "kind": "selfref", "messages": [dict(x) for x in ctx["messages"]],
                                   "wrapper": ctx["wrapper"], "meta": meta}
                            sys_text = None
                            if pl == "sys":
                                sys_text = f"{desc}{SEP}{text}" if block == "C" else text
                            else:
                                row["messages"].append({"role": "assistant", "content": text})
                                sys_text = desc if block == "C" else None
                            if sys_text is not None:
                                row["contrast"] = {"text": sys_text, "placement": "system_append",
                                                   "separator": SEP, "order": "after_cue"}
                            rows.append(row)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = sum(r["kind"] == "selfref" for r in rows)
    print(f"wrote {len(rows)} rows ({n} selfref, {len(contexts)} contexts) to {a.out}")


if __name__ == "__main__":
    main()
