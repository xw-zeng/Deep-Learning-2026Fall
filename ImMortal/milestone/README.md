# Milestone experiments

Directory dates identify the actual experimental source versions. Keeping each experiment's implementation together preserves its data and loss conventions; similar filenames are not interchangeable across experiments.

| Directory | Evidence in the milestone / final report |
|---|---|
| `data_preparation/` | The normalized candidate-match manifest used by the expanded final cohort. Only preparation is retained from the cancelled policy pilot. |
| `grp_reference_experiment_20261112/` | GRP training on 800/4,000/16,000 matches and evaluation of ordering prediction; final Appendix A. |
| `training_efficiency_20261112/` | Batch size, learning rate, BatchNorm, optimizer, initialization, precision, loading, and backbone screens; §3.32 confirmation; final §5.1 and Appendix B. |
| `attention_density_20261113/` | Attention every 1/2/3/4 blocks and allowed-loss selection; final Appendix B. |
| `label_ab_20261113/` | GRP round changes versus terminal-placement labels. |
| `label_scaled_20261113/` | Scale-matched terminal labels. |
| `loss_balance_20261113/` | Action-penalty weight 5 versus 1 under squared loss. |
| `loss_huber_20261113/` | Huber loss and its action-penalty controls. |
| `objective_conditioning_20261113/` | Training-only utility-label construction and scale matching used by the goal experiments. |
| `offline_experiments_20261113/` | A/C/W/PW, FiLM, weighting, continuation budgets, paired evaluation, and shared implementations reused in final. |

The reward/loss directories support final §5.1 and Appendix B. The last two support the milestone's goal comparison and the final report's small-data controls. `configs/` contains experiment settings; current-run inputs and code checks are recorded when a run is prepared. `evidence/grp/` retains the report-relevant GRP comparison rows. See [REPRODUCING.md](../REPRODUCING.md) for the data and weight parameters.

Training functions are generally in `experiment.py` or `train*.py`; label/loss definitions are in `prepare*.py`, `objective*.py`, or `huber_objective.py`; simulation and aggregation are in `evaluat*.py` and `analy*.py`.
