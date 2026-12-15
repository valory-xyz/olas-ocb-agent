# Interim code

Everything in this package is a stopgap: each module goes away once Pearl Connect or the Olas mech marketplace
does its job itself.

| Module | Goes away once | Replaced by | Used from |
|---|---|---|---|
| `readonly_fallback.py` (`FALLBACK_READ_ONLY`) | Connect flags its read-only tools (MCP's `readOnlyHint`) | Connect's flags (`policy.read_only_from`) | `policy.Policy` |

Removing a module: delete it, delete its import, and delete the tests named after it.
