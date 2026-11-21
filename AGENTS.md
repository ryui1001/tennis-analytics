# tennis-analytics development rules

## Project

Convert fixed-camera soft tennis doubles video into structured data: player
positions, ball trajectory, rally events, point outcomes and heatmaps.
Python is the main language; notebooks are for exploration only.

## Where things go

| Path | Contents | Git |
|---|---|---|
| `AGENTS.md` | These rules | tracked |
| `STATUS.md` | Current state, overwritten, keep under 150 lines | tracked |
| `README.md` | Human entry point, directory table | tracked |
| `pyproject.toml` | uv, ruff and pytest configuration | tracked |
| `docs/architecture.md` | System structure, data contracts | tracked |
| `docs/roadmap.md` | Stages and acceptance criteria | tracked |
| `docs/designs/` | One design per stage | tracked |
| `docs/superpowers/plans/` | Implementation plans | tracked |
| `src/tennis_analytics/` | Package code, split by responsibility | tracked |
| `scripts/` | Command line entry points | tracked |
| `notebooks/` | Exploration and plots, no production logic | tracked |
| `tests/` | Tests mirroring the package layout | tracked |
| `datasets/` | Videos and annotations | ignored |
| `results/` | Run outputs, acceptance evidence | ignored |
| `weights/` | Model weights | ignored |

Never commit videos, weights or run outputs. Never rewrite history with force
push.

## How work proceeds

1. Design under `docs/designs/s<n>-<topic>-design.md`.
2. Plan under `docs/superpowers/plans/<topic>.md`, split into tasks
   that each fit a test-first cycle.
3. Implement task by task: write the failing test, run it, implement, run it,
   commit.
4. Run the stage acceptance checks and save the evidence under `results/s<n>/`.
5. Record the result in `STATUS.md`. Close the stage only when every required
   criterion passes.

Design and plan filenames carry no dates; put dates in the document body
instead.

Acceptance criteria and their thresholds are set by the human partner. Do not
relax a threshold or drop a required check without explicit approval. How the
criteria are met is the implementer's decision.

## Code rules

- Python 3.11 or newer, type hints on public functions, no wildcard imports.
- One module, one responsibility. Keep files small enough to hold in context.
- Geometry and physics use metres and seconds. Never store frame counts where a
  duration is meant.
- A function that cannot produce a trustworthy result returns an explicit
  failure or low confidence. It never substitutes a guess.
- Prefer the standard library plus numpy and OpenCV. Add a dependency only when
  it removes more code than it brings.

## Testing rules

- Tests come first. A test that has never failed proves nothing.
- Never make a test pass by weakening it, and never edit an existing test to
  hide a regression.
- Skip and pending are not pass.
- When a stage criterion fails, record the measured value and the likely cause
  in `STATUS.md` before changing the code.

## Data and privacy

- Match videos stay local. Do not upload them to external services.
- Annotations live under `datasets/annotations/` and are the ground truth. Do
  not edit them to match model output.

## Language

- `AGENTS.md`, code, comments and commit messages: English.
- `README.md`, `docs/`, `STATUS.md`: Japanese, written directly in natural
  Japanese. The PLaMo translation server was retired on 2026-11-19, so the
  write-in-English-then-translate step no longer applies.

## Agent and Model Execution Roles

To prevent unnecessary token usage while maintaining high output quality:
- **Parent Agent (Antigravity session)**:
  - Role: Direction setting, architectural orchestration, requirement clarification, design decisions, supervision, test/code review, and human interaction.
  - Model: Gemini Hydrogen (High-tier / Orchestrator). Leads high-level decisions, task drafting, monitoring, and quality assurance.
- **Worker Subagent (Background / Local Qwen / OpenCode)**:
  - Role: Routine implementation tasks, writing test-first code, executing heavy test/evaluation commands, running benchmark scripts, and organizing raw results.
  - Tool / Environment: `opencode` CLI in the background, configured to run local Qwen (e.g. `strata/qwen3.8-flash-next-ud-iq4-xs-v31-mtp`) or local models, keeping token consumption minimal.
- **Workflow**:
  1. Parent (Hydrogen) deliberates and drafts the specific task specification and requirements.
  2. Worker agent (OpenCode / local Qwen) executes and implements in the background.
  3. Parent (Hydrogen) inspects git diff, verifies output, reviews code/evidence, and reports to the human partner.

