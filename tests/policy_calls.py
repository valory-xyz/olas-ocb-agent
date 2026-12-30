"""Shared by the tests that ask the policy directly, without a broker."""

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
