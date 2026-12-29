# AMIPO Phase 9 — Utility Evaluation Revision

This revision keeps the tested Phase 9 planner unchanged and replaces the notebook's
initial row-change utility proxy with modality-specific fidelity losses.

- Metadata utility: field-level preservation across device family, language, location region, and account-age bucket.
- Temporal utility: normalized loss from timestamp precision reduction, with a one-hour reference scale.
- Behavior utility: normalized numeric change plus categorical value preservation across behavior/interaction fields.

These are explicit experiment proxies, not universal utility metrics. The notebook also
prints a candidate diagnostic before running the planner so the privacy/utility objective
can be audited rather than assumed.

No source files are edited by the notebook.
