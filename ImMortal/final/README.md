# Final report evidence

| Report question | Implementation in `experiments/` |
|---|---|
| More distinct games or more training? (§5.2–5.3) | `prepare.py`, `protocol.py`, `train.py`, `paths.py`, `summarize.py` |
| Variable goal input versus pooled labels? (§5.3) | `objectives.py`, with milestone FiLM/data modules; `evaluate.py` |
| Do goal inputs change decisions? (§5.4) | `goal_switch_diagnostic.py`, `goal_followup.py` |
| Do changed decisions help the requested placement? (§5.4; Appendix D) | `four_pass_switch.py`, `evaluate.py` |
| Does training each goal separately help? (§5.5) | `specialists.py` |
| Do finer utilities change the answer? (§5.5; Appendix D) | `adjacent_labels.py`, `adjacent_queue.py` |
| Can independent outputs respond on unchanged features? (§5.5) | `separate_heads.py`, `head_pilot.py` |
| Is discard order useful beyond added representation? (§5.5) | `history.py`, `history_plan.py`, `history_audit.py` |
| Does human-action agreement capture the playing-strength gap? (§5.5; Appendix C) | `terminal_eval.py` |
| Are the saved comparisons internally consistent? (Appendix C) | `evidence.py`, `verify_results.py`, `reproduce_tables.py` |

`worker_final.py`, `queue_runtime.py`, and the small retained helper module `followthrough.py` support execution, locking, and checkpoint boundaries. The unattended monitor and progress-report generator are removed. `adjacent_queue.py` exposes preparation, worker, and verification functions without its observer loop. `goal_followup.py` retains the diagnostic and follow-up gate without a polling CLI.

## Evidence files

- `games.csv`: rank and placement points, keyed by cohort/model/budget/goal/seed/deal/seat; no player names or event trajectories.
- `expected.json`: numerical targets from the audited revised report.
- `paired_contrasts.csv`, `arena_by_seed.csv`: original final aggregate tables.
- `supplementary.json`: saved specialist, adjacent-rank, follow-up, and test completion summaries. These have a different verification scope from the raw outcome reaggregation.

`reproduce_tables.py` checks core/history/fresh-mode records. A copied diagnostic summary is not an independent rerun, and the report's proposed alternative-action simulations are future work, not implemented evidence.

Training and simulation use the parameterized entry point described in [REPRODUCING.md](../REPRODUCING.md).
