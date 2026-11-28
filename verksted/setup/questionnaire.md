# Setup: configure the factory once

Answers live in `../_shared/` as reference files. Every run reads them and no run asks them again. Each answer below is provisional until the owner confirms or adjusts it; on confirmation only the answer and its reasoning stay here.

## 1. Who is the workshop for, and what does a finished product look like?

Provisional answer: coding agents (Claude Code, opencode) and their orchestrator, working on `the-rule-and-compass`. A finished product is an open pull request, a merged integration branch, a gate report, a decision comment or a closed and cleaned issue, each with a `check.md` that says `pass`. Confirm or adjust.

## 2. Voice and tone: two examples that are right, one that is wrong

Provisional answer: right: "Gate on 9957f26: cargo test 1173 passed; cuda 1415 passed; rcsr-bench --tiny 27/27." Right: "Not verified: the CUDA suite." Wrong: "Everything probably passes now." Simple technical English, no em-dashes, present tense. Confirm or adjust.

## 3. Hard limits that never bend

Provisional answer: `../_shared/rules.md`. In short: one issue per worktree and PR, `Refs` not `Closes`, everything through the lock, no `pgrep -f`, no Python, one gate on the integration tip. Models (`../_shared/models.md`): Fable 5.2 plans extraordinarily hard cases, Opus plans the rest, Sonnet executes; planning and research agents use tractatus thinking, context7 and web search. Confirm or adjust.

## 4. What is always checked before anything ships, and can a machine do it?

Provisional answer: yes. Each stage's `## Check` is a command. The gate is `../_tools/gate.sh`. The structure of this workshop is `../_tools/links.sh`. A person decides only the closure verdict, and an independent verifier proposes it. Confirm or adjust.

## 5. What already exists that runs should reuse?

Provisional answer, with the machine values the run variables take:

Each value is defined, with its `RCSR_*` override, in [`../_tools/lib.sh`](../_tools/lib.sh); the table names the variable and does not repeat the value.

| Name | Defined in lib.sh as |
|---|---|
| Main checkout `ROOT` | `ROOT`, `WT` (worktrees) |
| Repo checkout of this workshop | `RCSR_ROOT` |
| Lock script | `L` (`RCSR_LOCK_SCRIPT`) |
| Build slot script | `B` (`RCSR_SLOT_SCRIPT`), `SLOTDIR` |
| Pause file | `PAUSE` |
| Gate logs | `$GATES` (`GATES` of `machine.md`) |
| CUDA architecture | `CUDA_ARCH` |
| Lean toolchain directory | `ELAN_BIN` (`RCSR_ELAN_BIN`) |
| Shared Lake packages directory | `LEAN_PACKAGES` (`RCSR_LEAN_PACKAGES`) |
| CUDA 13.0 sanitizer | `SANITIZER` (`RCSR_SANITIZER`) |
| Integration branch | `BASE` (`RCSR_BASE`) |
| Memory file `MEM` | the integration state file under the agent's project memory directory |
| Existing tools | `../../scripts/stacks.sh`, `../../scripts/stall-watch.sh`, `rcsr-launch`, `rcsr-rss` |

Confirm or adjust.
