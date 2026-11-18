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

### Examples

```
[ADD] Implement dropout reproduction training script
[FIX] Correct learning rate schedule for MNIST experiment
[REFACTOR] Extract data loading into separate utility module
[DOCS] Add setup instructions to README
[TEST] Add unit tests for dropout forward pass
[CHORE] Update PyTorch to 2.1.0 in requirements.txt
[REMOVE] Delete unused legacy preprocessing script
[PERF] Optimize batch data augmentation pipeline
```
