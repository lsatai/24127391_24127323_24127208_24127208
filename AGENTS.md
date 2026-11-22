# Agent Instructions

## Commit Message Convention

All commit messages **must** follow the format below. Use the appropriate prefix tag that describes the nature of the change:

| Prefix | Usage |
|---|---|
| `[ADD]` | New feature, file, module, or asset |
| `[FIX]` | Bug fix or error correction |
| `[REFACTOR]` | Code restructuring with no behavior change |
| `[DOCS]` | Documentation-only changes |
| `[STYLE]` | Formatting, whitespace, linting (no logic change) |
| `[TEST]` | Adding or updating tests |
| `[CHORE]` | Build scripts, CI config, dependency updates, tooling |
| `[REMOVE]` | Removing code, files, or deprecated features |
| `[PERF]` | Performance improvements |
| `[WIP]` | Work in progress (use sparingly) |

### Format

```
[PREFIX] Short imperative description (≤ 72 chars)
```

### Rules

1. **One prefix per commit** — pick the most relevant tag.
2. **Imperative mood** — write as a command: *"Add dropout layer"*, not *"Added dropout layer"*.
3. **Keep the subject line ≤ 72 characters** (prefix included).
4. **Atomic commits** — each commit should represent a single logical change. Don't bundle unrelated changes.
5. **No empty messages** — every commit must have a meaningful description after the prefix.

