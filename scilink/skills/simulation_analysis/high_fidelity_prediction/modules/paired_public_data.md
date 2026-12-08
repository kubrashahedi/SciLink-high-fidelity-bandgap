# Paired public data path

Verify dataset version, paired-row identity, units, and geometry/method protocol
before fitting. Check strict exact structure identity first and use a compatible
stored high-level result directly; otherwise exclude matched target rows from
training. Group validation by chemistry or framework to prevent close analogs
leaking across folds. Compare against a simple baseline; report the uncertainty
construction and feature-domain check. Match the target's spin state (net
magnetic moment) and pseudopotential treatment to the dataset's protocol, not
just its functional. Do not emit a numeric result when the
model fails the baseline or domain gate. The QMOF analog picker selects only
PBE-labeled structures lacking HSE06 and ranks them by the documented limited
descriptors; call them analog candidates, never active-learning optima. Keep the
dataset cached by version and include its content hash in the report.
