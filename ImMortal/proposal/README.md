# Proposal foundations

The proposal defines the questions and equal-data design; it contains no completed experiment or result to reproduce. These shared implementations realize that design and were used by the later reports. Their placement here does not imply they were completed when the proposal was submitted.

| Code | Role in the evidence pipeline |
|---|---|
| `foundation/immortal_data/audit.py` | Event normalization, stable rank calculation, visibility/action checks, and match identity audits. |
| `foundation/immortal_data/runtime.py` | Pinned Mortal loader and causal visible-state/label extraction. |
| `foundation/immortal_data/stream.py` | Match-based input streaming. |
| `foundation/immortal_grp/data.py` | Month-stratified source indexing, split construction, and sealed-test handling. |
| `foundation/immortal_train/common.py` | Shared deterministic initialization, RNG save/restore, model digest, and checkpoint writing. Old pilot training routines are removed. |

No PPO, online planning, or hidden-hand predictor is included: these did not provide the evidence used in the submitted reports.
