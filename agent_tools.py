"""Small CLI so a scheduled Claude Code agent can act as the forecasting bot.

The agent does the research and reasoning itself (see BOT_AGENT.md); this
script only talks to the Metaculus API. It needs METACULUS_TOKEN in the
environment and imports nothing beyond requests and numpy.

    python agent_tools.py list [--tournament minibench] [--all]
    python agent_tools.py show POST_ID
    python agent_tools.py forecast POST_ID forecast.json

forecast.json holds {"comment": "...reasoning...", and one of:
    "probability": 0.37                                  (binary)
    "probabilities": {"Option A": 0.6, "Option B": 0.4}  (multiple choice)
    "percentiles": {"10": 12.0, "50": 30.0, "90": 70.0}  (numeric / date / discrete;
                                                         date values as unix seconds)
}
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import requests

API = "https://www.metaculus.com/api"


def _headers() -> dict:
    token = os.environ.get("METACULUS_TOKEN")
    if not token:
        # In Claude Code cloud sessions the token can be stored as a network
        # secret, which the proxy adds to requests to www.metaculus.com.
        return {}
    return {"Authorization": f"Token {token}"}


def _get(path: str, **params) -> dict:
    r = requests.get(f"{API}{path}", headers=_headers(), params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def _post(path: str, payload) -> dict | None:
    r = requests.post(f"{API}{path}", headers=_headers(), json=payload, timeout=60)
    if not r.ok:
        sys.exit(f"POST {path} failed {r.status_code}: {r.text[:500]}")
    return r.json() if r.content else None


def list_open(tournament: str, include_done: bool) -> list[dict]:
    out, offset = [], 0
    while True:
        data = _get("/posts/", tournaments=[tournament], statuses="open",
                    limit=50, offset=offset, order_by="-hotness")
        posts = data.get("results", [])
        for p in posts:
            q = p.get("question")
            if not q:  # group/conditional posts are skipped
                continue
            done = bool(((q.get("my_forecasts") or {}).get("latest") or {}).get("forecast_values"))
            if done and not include_done:
                continue
            out.append({"post_id": p["id"], "question_id": q["id"], "type": q["type"],
                        "title": q["title"], "already_forecast": done,
                        "closes": q.get("scheduled_close_time")})
        if not data.get("next") or not posts:
            return out
        offset += len(posts)


def show(post_id: int) -> dict:
    p = _get(f"/posts/{post_id}/")
    q = p["question"]
    keep = ["id", "type", "title", "description", "resolution_criteria", "fine_print",
            "unit", "options", "scaling", "open_upper_bound", "open_lower_bound",
            "scheduled_close_time", "scheduled_resolve_time"]
    return {"post_id": post_id, **{k: q.get(k) for k in keep}}


def _cdf(percentiles: dict, q: dict) -> list[float]:
    """Piecewise-linear CDF over Metaculus's grid, respecting bound rules."""
    s = q["scaling"]
    lo, hi, zp = float(s["range_min"]), float(s["range_max"]), s.get("zero_point")
    n_out = s.get("inbound_outcome_count") or 200
    size = n_out + 1
    pts = sorted((float(v), float(k) / 100) for k, v in percentiles.items())
    xs = np.array([p[0] for p in pts])
    ps = np.array([p[1] for p in pts])
    if np.any(np.diff(xs) <= 0) or np.any(np.diff(ps) <= 0):
        sys.exit("percentiles must be strictly increasing in both value and level")

    # grid in real units (log scale when zero_point is set)
    t = np.linspace(0, 1, size)
    if zp is not None:
        zp = float(zp)
        deriv = (hi - zp) / (lo - zp)
        grid = lo + (hi - lo) * (deriv ** t - 1) / (deriv - 1)
    else:
        grid = lo + (hi - lo) * t

    # extrapolate tails linearly in probability, then clip
    slope_lo = (ps[1] - ps[0]) / (xs[1] - xs[0])
    slope_hi = (ps[-1] - ps[-2]) / (xs[-1] - xs[-2])
    cdf = np.interp(grid, xs, ps)
    cdf = np.where(grid < xs[0], ps[0] - slope_lo * (xs[0] - grid), cdf)
    cdf = np.where(grid > xs[-1], ps[-1] + slope_hi * (grid - xs[-1]), cdf)

    lo_min = 0.001 if q.get("open_lower_bound") else 0.0
    hi_max = 0.999 if q.get("open_upper_bound") else 1.0
    cdf = np.clip(cdf, lo_min, hi_max)
    cdf[0] = lo_min if q.get("open_lower_bound") else 0.0
    cdf[-1] = hi_max if q.get("open_upper_bound") else 1.0

    # Metaculus requires every step to rise by at least 0.01/(size-1): blend
    # with a straight ramp between the end points to guarantee that.
    span = cdf[-1] - cdf[0]
    w = min(0.05, 0.011 / span)
    ramp = np.linspace(cdf[0], cdf[-1], size)
    cdf = (1 - w) * np.maximum.accumulate(cdf) + w * ramp
    return [round(float(v), 6) for v in cdf]


def forecast(post_id: int, spec: dict) -> None:
    q = show(post_id)
    qtype = q["type"]
    if qtype == "binary":
        p = float(spec["probability"])
        payload = {"probability_yes": min(max(p, 0.01), 0.99)}
    elif qtype == "multiple_choice":
        probs = {k: float(v) for k, v in spec["probabilities"].items()}
        if set(probs) != set(q["options"]):
            sys.exit(f"options must be exactly {q['options']}")
        probs = {k: max(v, 0.005) for k, v in probs.items()}
        total = sum(probs.values())
        payload = {"probability_yes_per_category": {k: v / total for k, v in probs.items()}}
    elif qtype in ("numeric", "date", "discrete"):
        payload = {"continuous_cdf": _cdf(spec["percentiles"], q)}
    else:
        sys.exit(f"unsupported question type {qtype}")

    comment = spec.get("comment", "").strip()
    if not comment:
        sys.exit("a reasoning comment is required for every forecast")
    _post("/questions/forecast/", [{"question": q["id"], "source": "api", **payload}])
    _post("/comments/create/", {"text": comment, "parent": None, "included_forecast": True,
                               "is_private": True, "on_post": post_id})
    print(json.dumps({"posted": post_id, "type": qtype}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("list")
    a.add_argument("--tournament", default="minibench")
    a.add_argument("--all", action="store_true", help="include already forecast")
    b = sub.add_parser("show")
    b.add_argument("post_id", type=int)
    c = sub.add_parser("forecast")
    c.add_argument("post_id", type=int)
    c.add_argument("spec_file")
    args = ap.parse_args()

    if args.cmd == "list":
        print(json.dumps(list_open(args.tournament, args.all), indent=1))
    elif args.cmd == "show":
        print(json.dumps(show(args.post_id), indent=1))
    else:
        with open(args.spec_file) as f:
            forecast(args.post_id, json.load(f))


if __name__ == "__main__":
    main()
