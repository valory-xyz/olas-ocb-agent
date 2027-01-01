"""Property test: approvals and idempotency against olas-ocb-agent's real Policy.

The session caps are Connect's (on the session token; tests/mock_connect enforces them), so the policy only decides
whether to ask. Random sequences of value calls, with retries that reuse a request id with the same or changed
arguments, in auto and ask mode. After every call:
- a retry of any approved (id, args) that was sent is allowed and asks nobody;
- a retry with changed args goes through every check again (it is logged as a new check, and asked about in 'ask');
- in 'auto' nobody is ever asked.
"""

from __future__ import annotations

import random

from policy_calls import decide

from olas_ocb_agent.policy import Policy

MECH = "0x" + "cd" * 20


def _call(rng: random.Random, rid: str | None):
    if rng.random() < 0.5:
        value = rng.choice([0, 10**14, "0x2386f26fc10000", 10**17])
        return "safe_transaction", {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": value, "request_id": rid}
    pay = rng.choice([10**4, 10**5, 10**16])
    return "mech_request", {
        "chain": "gnosis",
        "priority_mech": MECH,
        "prompt": "q",
        "tool": "t",
        "max_payment": pay,
        "request_id": rid,
    }


def run(seed: int, n_calls: int = 40) -> dict:
    rng = random.Random(seed)
    mode = rng.choice(["auto", "ask"])
    asked = []

    def approver(summary, closed):
        asked.append(summary)
        return rng.random() < 0.8

    p = Policy(mode=mode, approver=approver)
    history: list[tuple[str, dict, bool]] = []
    out = {"violations": [], "replays": 0, "changed_retries": 0}
    for _ in range(n_calls):
        r = rng.random()
        if history and r < 0.25:  # replay an earlier call exactly
            tool, args, was_allowed = rng.choice(history)
            before = len(asked)
            d = decide(p, tool, dict(args), sent=True)
            if was_allowed and args.get("request_id"):
                out["replays"] += 1
                if not d.allowed or len(asked) != before:
                    out["violations"].append("an approved retry was refused or asked again")
            history.append((tool, args, d.allowed))  # a declined call asked again may be approved this time
        elif history and r < 0.4:  # same id, changed args
            tool, args, _ = rng.choice(history)
            if not args.get("request_id"):
                continue
            new_tool, new_args = _call(rng, args["request_id"])
            if new_args == args or any(t == new_tool and a == new_args and ok for t, a, ok in history):
                continue
            out["changed_retries"] += 1
            n_log, before = len(p.log), len(asked)
            d = decide(p, new_tool, new_args, sent=True)
            if len(p.log) != n_log + 1 or (mode == "ask" and len(asked) != before + 1):
                out["violations"].append("a changed-args retry was not checked again")
            history.append((new_tool, new_args, d.allowed))
        else:
            rid = f"r{rng.randrange(1000)}" if rng.random() < 0.7 else None
            tool, args = _call(rng, rid)
            history.append((tool, args, decide(p, tool, args, sent=True).allowed))
        if mode == "auto" and asked:
            out["violations"].append("auto mode asked")
    return out


def test_approvals_and_retries_hold_over_random_sequences():
    rs = [run(seed) for seed in range(500)]
    assert [v for r in rs for v in r["violations"]] == []
    assert sum(r["replays"] for r in rs) > 200 and sum(r["changed_retries"] for r in rs) > 200  # both exercised


def test_replaying_any_approved_args_set_is_free():
    asked = []
    p = Policy(mode="ask", approver=lambda s, closed: asked.append(s) or True)
    a = {"chain": "gnosis", "target": "0x" + "ab" * 20, "value": 10**15, "request_id": "r1"}
    b = {**a, "value": 2 * 10**15}
    decide(p, "safe_transaction", a, sent=True)
    decide(p, "safe_transaction", b, sent=True)
    assert decide(p, "safe_transaction", a).allowed and len(asked) == 2  # both sets were approved: not asked again
