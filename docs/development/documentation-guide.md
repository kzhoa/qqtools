# Documentation guide

Audience split: `README.md` and `docs/guides/` target human users (readable walkthroughs, examples, diagrams). `AGENTS.md`, `docs/development/`, `docs/spec/`, and `docs/adr/` target coding agents—optimize for high information density (invariants, tables, commands, entry paths; omit generic advice and filler prose).

## Locations

| Location | Responsibility |
| --- | --- |
| Root `AGENTS.md` | Mandatory execution contract, gates, scenario navigation |
| `docs/development/` | Agent-facing engineering rules: style, tooling, workflow, testing, compatibility, architecture, governance |
| `docs/spec/` | Authoritative product/runtime contracts, persisted formats, [compatibility-registry.toml](../spec/compatibility-registry.toml) |
| `docs/adr/` | Current design rationale only. Cite the ADR at the behavior it protects in the spec. Update it in place and keep superseded versions in Git. |
| `README.md`, `docs/guides/` | Human-facing installation, usage, and workflows |
| `tests/readme.md` | Test directory map and common entry commands |
| `.dev/work-item.md` | Disposable, non-sensitive feature-branch state (stripped on promotion) |
| Ignored `docs/pitch/` / private config | Private planning and preferences; never a public dependency |

## Rules

- **Public self-sufficiency:** Never link to ignored private paths (`docs/pitch/**`, local notes) from tracked docs. Public docs must suffice to use, operate, verify, and maintain `qqtools`.
- **When to update:** Update affected specs/guides when CLI/API behavior, config, persisted formats, migration, recovery, or dev procedures change. Do not add permanent design docs for behavior-preserving internal refactors or ordinary bug fixes.
- **Verify against code:** Check actual paths, CLI flags, symbols, and behavior before documenting. Distinguish assumptions from verified facts.
- **Language and naming:** English only (headings, tables, prose). Use `kebab-case` for new `docs/development/` files; preserve established spec filenames. Avoid temporary suffixes (`final`, `new`).
- **Links and single source of truth:** Use relative Markdown links; root commands at repo root. Link to authoritative policies instead of duplicating rules across files. When moving/renaming docs, update all incoming/outgoing links and check for zero broken links/anchors before delivery.
- **Compatibility docs:** Policy lives in [compatibility-governance.md](compatibility-governance.md); unfinished items live in [compatibility-registry.toml](../spec/compatibility-registry.toml).
