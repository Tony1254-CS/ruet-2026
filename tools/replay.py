from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx


DEFAULT_NIGHT0 = (
    Path(__file__).resolve().parents[2]
    / "BYTECITY_AIHackathon_RUET_CSEFEST_2K27"
    / "problem_set"
    / "Night_Watch_Night_0.json"
)


def diff_response(seq: int, expected_status: int, expected_body: dict[str, Any], got_status: int, got_body: Any) -> list[str]:
    errs: list[str] = []
    if got_status != expected_status:
        errs.append(f"seq={seq}: status expected {expected_status}, got {got_status} body={got_body}")
        return errs
    if not isinstance(got_body, dict):
        errs.append(f"seq={seq}: body is not dict: {got_body}")
        return errs

    for field in ("decision", "reason_codes", "matched_rules", "actions"):
        if got_body.get(field) != expected_body.get(field):
            errs.append(f"seq={seq}: {field} expected {expected_body.get(field)!r}, got {got_body.get(field)!r}")

    if "balance_after" in expected_body:
        if got_body.get("balance_after") != expected_body["balance_after"]:
            errs.append(
                f"seq={seq}: balance_after expected {expected_body['balance_after']!r}, got {got_body.get('balance_after')!r}"
            )

    if "facts" in expected_body:
        exp_facts = expected_body["facts"]
        got_facts = got_body.get("facts")
        if not isinstance(got_facts, dict):
            errs.append(f"seq={seq}: facts expected dict, got {got_facts!r}")
        else:
            for k, v in exp_facts.items():
                if k not in got_facts:
                    errs.append(f"seq={seq}: facts missing key {k!r} (expected {v!r})")
                elif got_facts[k] != v or type(got_facts[k]) is not type(v):
                    errs.append(f"seq={seq}: facts[{k!r}] expected {v!r}, got {got_facts[k]!r}")
            extra = set(got_facts.keys()) - set(exp_facts.keys())
            if extra:
                errs.append(f"seq={seq}: facts has unexpected keys {sorted(extra)}")
    return errs


async def replay(base_url: str, night_path: Path) -> int:
    data = json.loads(night_path.read_text(encoding="utf-8"))
    deliveries = data["deliveries"]
    waves = data.get("waves", [])
    base = base_url.rstrip("/")

    async with httpx.AsyncClient(timeout=10.0) as client:
        h = await client.get(f"{base}/health")
        print(f"GET /health -> {h.status_code} {h.text}")
        if h.status_code != 200:
            return 1

        all_errs: list[str] = []
        i = 0
        while i < len(deliveries):
            d = deliveries[i]
            if d.get("wave") == "ooo" and "block" in d:
                blk = d["block"]
                group = [d]
                j = i + 1
                while j < len(deliveries) and deliveries[j].get("wave") == "ooo" and deliveries[j].get("block") == blk:
                    group.append(deliveries[j])
                    j += 1

                if blk < len(waves) and "order" in waves[blk]:
                    by_seq = {item["event"]["seq"]: item for item in group}
                    ordered_group = [by_seq[s] for s in waves[blk]["order"] if s in by_seq]
                    if len(ordered_group) == len(group):
                        group = ordered_group

                async def send_one(item: dict[str, Any], delay_s: float) -> tuple[dict[str, Any], httpx.Response]:
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)
                    resp = await client.post(f"{base}/decide", json=item["event"])
                    return item, resp

                results = await asyncio.gather(
                    *(send_one(item, idx * 0.05) for idx, item in enumerate(group))
                )
                for item, resp in results:
                    seq = item["event"]["seq"]
                    got_body = resp.json()
                    print(f"seq={seq} (ooo) -> {resp.status_code} {json.dumps(got_body)}")
                    all_errs.extend(diff_response(seq, item["status"], item["body"], resp.status_code, got_body))
                i = j
            else:
                resp = await client.post(f"{base}/decide", json=d["event"])
                seq = d["event"]["seq"]
                got_body = resp.json()
                print(f"seq={seq} -> {resp.status_code} {json.dumps(got_body)}")
                all_errs.extend(diff_response(seq, d["status"], d["body"], resp.status_code, got_body))
                i += 1

    if all_errs:
        print("\nFAILURES:")
        for e in all_errs:
            print(" -", e)
        return 1
    print("\nALL NIGHT 0 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_NIGHT0
    raise SystemExit(asyncio.run(replay(url, path)))
