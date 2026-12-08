# Rare-earth MOF transfer context

For lanthanide/actinide MOFs, record the substituted site and local coordination,
oxidation/f-electron assumption, pseudopotential or basis treatment, Hubbard-U
definition/projector, initial spin and magnetic order, and SOC. A general MOF
score does not establish element- or state-specific transfer. Prioritize matched
literature and flag when the target has little same-element paired coverage.
Do not choose U, valence, or magnetic ground state from the element name alone.
QMOF computes Pr–Lu (except Ce/La) with VASP `_3` PAW potentials that keep 4f
electrons in the core, so its labels transfer only to an f-in-core target; treat
an explicit-4f, +U, or SOC target as unsupported by those labels. Calibrate
per lanthanide, and check the high-fidelity method on the matching Ln2O3,
whose measured gap is known; HSE06 misplaces the empty 4f level of Sm, Eu and
Yb oxides by about 1.6–1.9 eV.
