---
doc_type: adr
adr_id: ADR-QPIPELINE-0003
status: accepted
updated_at: 2027-01-01
---

# ADR-QPIPELINE-0003: Scheduler triggers

A plateau scheduler needs a fresh validation metric, so `plateau` runs strictly on
`valid_end`. An update-driven schedule instead tracks changes to the model, so
changing validation frequency must not silently alter its learning-rate curve;
declarative YAML schedules (`OptimPlan`) therefore run strictly on `optimizer_step`
(using epoch suffixes such as `10epoch` when epoch-denominated lengths are desired).
Python-injected custom schedulers bind an explicit trigger
(`optimizer_step` or `valid_end`) so no schedule advances at both boundaries.
