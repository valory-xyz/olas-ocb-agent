"""Shared by the tests that ask the policy, directly or through a broker."""

import time

from olas_ocb_agent.policy import Decision, Policy


def decide(
    policy: Policy, tool: str, args: dict, reason: str | None = None, surface: str = "mcp", sent: bool = False
) -> Decision:
    """The policy's decision on a call made in the running turn (one is started if none runs). sent: an allowed call
    also reaches Connect, as the broker reports it."""
    turn = policy.current_turn() or policy.begin_turn()
    d = policy.check(tool, args, reason, turn=turn, surface=surface)
    if sent and d.allowed:
        policy.sent(tool, args)
    return d


def raise_(e: Exception):
    """For a lambda that fails."""
    raise e


def yes(asked: list):
    """An approver that keeps each prompt in `asked` and says yes."""
    return lambda prompt, closed: asked.append(prompt) or True


def wait_until(met, what: str = "it never happened", seconds: float = 15) -> None:
    end = time.monotonic() + seconds
    while not met():
        assert time.monotonic() < end, what
        time.sleep(0.01)


# ---- calldata ----------------------------------------------------------------------------------------------------


def word(v) -> str:
    """An address or a number as 32 bytes of hex."""
    return (v[2:].lower() if isinstance(v, str) else f"{v:x}").rjust(64, "0")


def transfer(to: str, n: int) -> str:
    return "0xa9059cbb" + word(to) + word(n)


def approve(spender: str, n: int) -> str:
    return "0x095ea7b3" + word(spender) + word(n)


def transfer_from(owner: str, to: str, n: int) -> str:
    return "0x23b872dd" + word(owner) + word(to) + word(n)
