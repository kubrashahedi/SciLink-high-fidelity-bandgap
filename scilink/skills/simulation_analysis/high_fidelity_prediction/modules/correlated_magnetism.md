# Correlated and magnetic transfer context

Keep the magnetic initialization/order, SOC choice, correlated subspace, and U
definition consistent across fidelity labels. Treat alternative states as
separate comparisons unless the requested observable explicitly averages them.
Open-shell results have a less systematic low-to-high-fidelity correction than
closed-shell ones; require same-metal open-shell analogs before trusting an
estimate, and widen the uncertainty when the spin state is unknown.
Do not infer a ground state or U from software defaults; ground those choices in
material-matched literature or label them unresolved in the reference plan.
