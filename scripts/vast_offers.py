"""List Vast.ai GPU offers that fit this project's pods, cheapest first (public offer search; no account needed).

    python scripts/vast_offers.py                         # 1 GPU, >= 44 GB, the defaults below
    python scripts/vast_offers.py --gpus 2 --gpu A40 L40S # a 2-GPU box for a parallel task queue
    python scripts/vast_offers.py --min-vram 80 --top 10

$/hr includes the container disk (--disk GB at the host's storage price). Defaults follow the pod checks
(scripts/pod_check.sh): verified hosts, reliability >= 0.98, driver CUDA >= 13.2, download >= 500 Mbps, direct SSH
ports. Rent an offer in the console (cloud.vast.ai, search its ID) with a PyTorch image, --disk GB of container disk
and "Direct ssh"; then run pod_check.sh, sync_to_pod.sh and setup_pod.sh as on RunPod (README "Pods").
Live numbers move by the minute; this is a snapshot.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request

API = "https://console.vast.ai/api/v0/bundles/"
# x86 datacenter/workstation cards with full bf16 that run the pinned vLLM/torch. Left out on purpose: GB10 (ARM),
# CMP mining cards (crippled compute), modded 48 GB consumer cards. The search returns at most ~64 offers, so filtering
# by name in the query (not afterwards) keeps cheap unsuitable cards from crowding the list.
GOOD_GPUS = [
    "A40", "L40S", "L40", "RTX A6000", "RTX 6000Ada", "RTX 5880Ada", "RTX PRO 5000",
    "RTX PRO 6000 S", "RTX PRO 6000 WS", "RTX PRO 6000 Max-Q",
    "A100 PCIE", "A100 SXM4", "A100X", "A800 PCIE", "H100 PCIE", "H100 SXM", "H100 NVL", "H200", "H200 NVL",
]


def search(args: argparse.Namespace) -> list[dict]:
    q = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": args.gpus},
        "gpu_ram": {"gte": args.min_vram * 1000},
        "reliability2": {"gte": args.min_rel},
        "cuda_max_good": {"gte": args.min_cuda},
        "inet_down": {"gte": args.min_down},
        "disk_space": {"gte": args.disk},
        "direct_port_count": {"gte": 1},
        "type": "on-demand",
        "limit": 1000,
        "order": [["dph_total", "asc"]],
    }
    names = GOOD_GPUS if not args.gpu else (None if args.gpu == ["any"] else args.gpu)
    if names:
        q["gpu_name"] = {"in": names}
    url = API + "?q=" + urllib.parse.quote(json.dumps(q))
    req = urllib.request.Request(url, headers={"User-Agent": "sal-vast-offers"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r).get("offers", [])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpus", type=int, default=1, help="GPUs per machine")
    p.add_argument("--min-vram", type=float, default=44, help="GB per GPU (44 admits the 48 GB cards)")
    p.add_argument("--gpu", nargs="*", help="exact Vast GPU names, e.g. A40 L40S 'RTX A6000' 'A100 SXM4' (default: GOOD_GPUS; 'any' = no filter)")
    p.add_argument("--disk", type=float, default=250, help="container disk GB (priced in)")
    p.add_argument("--min-rel", type=float, default=0.98)
    p.add_argument("--min-cuda", type=float, default=13.2)
    p.add_argument("--min-down", type=float, default=500, help="Mbps")
    p.add_argument("--max-price", type=float, default=None, help="$/hr including disk")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--json", action="store_true", help="print the raw offers")
    args = p.parse_args()

    offers = search(args)
    for o in offers:
        o["_hr"] = (o.get("dph_base") or 0) + (o.get("storage_cost") or 0) * args.disk / 730
    offers = [o for o in offers if args.max_price is None or o["_hr"] <= args.max_price]
    offers.sort(key=lambda o: o["_hr"])
    if args.json:
        print(json.dumps(offers[: args.top], indent=1))
        return
    capped = " (the API's cap; tighten filters to see others)" if len(offers) >= 64 else ""
    print(f"{len(offers)} offers{capped} ({args.gpus} GPU, >= {args.min_vram:g} GB, {args.disk:g} GB disk, rel >= {args.min_rel},"
          f" CUDA >= {args.min_cuda}, down >= {args.min_down:g} Mbps)")
    hdr = f"{'id':>9}  {'gpu':<22} {'GB':>4} {'$/hr':>6} {'$/gpu':>6} {'rel':>5} {'cuda':>5} {'down':>6} {'dc':>2}  where"
    print(hdr)
    for o in offers[: args.top]:
        name = f"{o['num_gpus']}x {o['gpu_name']}"
        print(f"{o['id']:>9}  {name:<22} {o['gpu_ram'] / 1000:>4.0f} {o['_hr']:>6.2f} {o['_hr'] / o['num_gpus']:>6.2f}"
              f" {o['reliability2']:>5.3f} {o.get('cuda_max_good') or 0:>5.1f} {o.get('inet_down') or 0:>6.0f}"
              f" {'y' if o.get('hosting_type') == 1 else '':>2}  {o.get('geolocation') or '?'}")


if __name__ == "__main__":
    main()
