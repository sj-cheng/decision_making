# Historical research direction (2026-10-25)

The plan at that time was [geometry-guided neural tree expansion under local
occlusion](protocols/L45_RESEARCH_DIRECTIONS_20261025.md). First repair and audit
rollout legality and estimation reliability, then compare G, T and T+Geo.
Network training follows only if geometry-enhanced search and its teacher
provide additional value. The isolated reliability implementation is
`code/solvers/reliable_local_pursuit.py`; frozen experiments remain intact.
The first engineering audit is
[`current/L系列实验输出/l45_rollout_reliability_20261025/REPORT.md`](../current/L系列实验输出/l45_rollout_reliability_20261025/REPORT.md).
The subsequent witnessed-recovery version is
`code/solvers/reliable_local_pursuit_v2.py`, with
[recovery and fixed-history coverage checks](../current/L系列实验输出/l45_estimator_recovery_20261025/REPORT.md).
Recovery reliability and estimator coverage are reported separately; no new
neural training or deployment change follows from an engineering pass.
The subsequent [normal multimodal estimation validation](../current/L系列实验输出/l45_multimodal_estimator_20261025/REPORT.md)
compares five estimators on fixed development and unseen histories. Its
candidate failed the frozen quality gates and was not adopted for search.
The later [wall-turn and geometric-export study](../current/L系列实验输出/l45_corner_turn_estimator_20261025/REPORT.md)
passed its new-history estimator gates and provides a
[frozen shared research estimator](../current/L系列实验输出/l45_corner_turn_estimator_20261025/frozen_estimator/README.md).
It preserves weighted-sample semantics and records initialization cost separately;
deployment, search-effect comparisons and neural training remain unchanged.
The subsequent [weighted search interface audit (2026-10-26)](../current/L系列实验输出/l45_weighted_search_interface_v2_20261026/REPORT.md)
preserves frozen D and verifies weighted root sampling, its motion kernel,
legal simulation and exact replay on development histories. The full 50 ms
gate fails: first-occlusion graph reconstruction alone exceeds the budget.
Search-effect comparisons, independent efficacy confirmation and training
therefore remain gated; the initial failed geometry audit is also retained.
After explicit user authorization to evaluate the 1 s high-level research
period with a 200 ms controller budget, the
[frozen-D closed-loop study](../current/L系列实验输出/l45_closed_loop_D_20261026/REPORT.md)
completed 72 development and 144 unseen-confirmation games. Confirmation
legal captures were G 42/48, T 38/48 and T+Geo 38/48. Neither T over G nor
T+Geo over T passed the preregistered additional-value test; T also had a
higher failure-penalized completion cost. No network training or deployment
change follows. The previous 50 ms failure remains a separate historical
result, and this study does not resolve that reconstruction bottleneck.
The subsequent [exact repeat and rollout diagnosis](../current/L系列实验输出/l45_search_diagnosis_repeat_20261026/REPORT.md)
reran all 144 confirmation games with 144/144 identical scientific traces.
A common-root model experiment found that repeating a root displacement
undervalues the continuation of G compared with recomputing its geometric
action; extending the horizon alone did not reverse the action-value gaps.
This is a diagnostic on known histories, not an adopted search revision or
a new independent capture-benefit confirmation.
The [single-mechanism rollout-replanning study](../current/L系列实验输出/l45_rollout_replan_exact_20261026/REPORT.md)
then completed 120 development and 240 new-confirmation games, keeping D
and the original G/T/T+Geo immutable. Exact geometry reuse was verified
bit-for-bit; an earlier slow execution prototype and its 62 completed
development games remain archived separately. Confirmation captures were
G 47/48, T 41/48, T+Geo 40/48, replanned T 43/48 and replanned T+Geo 40/48.
Neither revision passed the preregistered benefit tests. This modification
direction is stopped; no new modules, network training or deployment change
follow from the experiment.

## Local-observation search and RL

The obstacle/local-observation pipeline is documented in
[`docs/protocols/SEARCH_RL.md`](protocols/SEARCH_RL.md). It adds anonymous team belief tracking,
root-sampled search, search distillation and PPO fine-tuning with independent
evaluation maps and resumable training. Build with `python code/l45/build_local_rl.py`,
then launch `python -u code/search_rl/run_search_rl_pipeline.py --workers 16`.
Outputs and progress are under `current/search_rl_v1/`; formal multi-seed runs
are gated by the pilot comparison. The new swept-collision protocol is opt-in.
