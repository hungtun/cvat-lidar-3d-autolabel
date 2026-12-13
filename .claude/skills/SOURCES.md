# Vendored design skills

Project-level Claude Code skills for the CVAT UI rebuild ([docs/archive/UI_REBUILD_PLAN.md](../../docs/archive/UI_REBUILD_PLAN.md)).
Markdown only: no scripts, hooks or agents were copied. Each folder keeps its upstream LICENSE.
Fetched 2026-12-03.

| Skill | Phase | Upstream (commit) | License |
| --- | --- | --- | --- |
| `apple-design` | 1 Build | [emilkowalski/skills](https://github.com/emilkowalski/skills) `skills/apple-design` (f2a50de0df80) | MIT |
| `adapt` | 1 Build | [pbakaus/impeccable](https://github.com/pbakaus/impeccable) `.claude/skills/impeccable/reference/adapt.md` (85c3eeb74b44), wrapped as a standalone skill | Apache-2.0 |
| `emil-design-eng` | 2 Interaction | [emilkowalski/skills](https://github.com/emilkowalski/skills) `skills/emil-design-eng` (f2a50de0df80) | MIT |
| `interaction-design` | 2 Interaction | [wshobson/agents](https://github.com/wshobson/agents) `plugins/ui-design/skills/interaction-design` (e66c24f24d47) | MIT |
| `better-interface` | 3 Audit | [jakubkrehel/skills](https://github.com/jakubkrehel/skills) `skills/better-interface` (672ae44ace6a) | MIT |
| `better-accessibility` | 3 Audit | same repo | MIT |
| `better-layout`, `better-writing`, `better-typography`, `better-colors`, `better-ui`, `better-motion` | 3 Audit | same repo; `better-interface` loads all of them | MIT |

## Changes from upstream

- `adapt/SKILL.md`: frontmatter added; the link to `adapt.native.md` and the `/impeccable polish` hand-off were
  replaced, because the full `impeccable` skill depends on its 570 KB launcher script, hooks and agents, which
  were not installed.
- Everything else is byte-for-byte upstream.

## Not installed

- `interface-review` (jakubkrehel): user-invoked review of a diff or PR. `better-interface` points to it for
  change-scoped reviews; add it if that workflow is wanted.
- The rest of `impeccable` (`audit`, `polish`, `critique`, `live`, ...).

## Updating

Re-fetch the files from the commits above (for example with `gh api -H "Accept: application/vnd.github.raw"
repos/<owner>/<repo>/contents/<path>`), read the diff, then copy.
