"""Load only the high-fidelity guidance needed for an explicit UI workflow."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

_RARE_EARTH = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Ac", "Th", "Pa", "U", "Np",
    "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
}
_MAGNETIC_ELEMENTS = {"Fe", "Co", "Ni", "Mn", "Cr", "V", "Cu", "Ru", "Rh", "Pd"}
_ELEMENTS = re.compile(r"(?<![A-Za-z])(" + "|".join(
    sorted(_RARE_EARTH, key=len, reverse=True)
) + r")(?![a-z])")
_RARE_WORDS = re.compile(
    r"\b(lanthanide|lanthanoid|rare[- ]earth|actinide|4f|5f|ytterbium|"
    r"gadolinium|cerium|europium|neodymium|samarium|terbium|dysprosium)\b",
    re.I,
)
_MAGNETIC = re.compile(
    r"\b(spin|magnet\w*|hubbard\s*[- ]?u|soc|spin[- ]orbit|valence)\b|"
    r"\b(?:pbe|dft)\s*\+\s*u\b", re.I
)
_MAGNETIC_FORMULA = re.compile(
    r"(?<![A-Za-z])(?:Fe|Co|Ni|Mn|Cr|V|Cu|Ru|Rh|Pd)(?=[A-Z0-9])"
)
_MAGNETIC_NAMES = re.compile(
    r"\b(iron|cobalt|nickel|manganese|chromium|vanadium|copper|ruthenium|"
    r"rhodium|palladium)\b", re.I
)


def _elements(text: str, structure_elements: Iterable[str] = ()) -> set[str]:
    found = set(_ELEMENTS.findall(text))
    known = set(structure_elements) & _RARE_EARTH
    # A bare "U" commonly means Hubbard U. Treat it as uranium from prose only
    # when a formula-like token or the element name makes that reading clear.
    if "U" in found and "U" not in known and not re.search(
        r"\buranium\b|\bU(?=[A-Z0-9])", text, re.I
    ):
        found.discard("U")
    return found | known


def load_high_fidelity_context_modules(
    workflow: str,
    context_text: str = "",
    structure_elements: Iterable[str] = (),
) -> dict[str, str]:
    """Load route-specific instructions, plus material-triggered specialist notes.

    This selector performs no web or literature calls. Call it only inside an
    explicitly selected workflow, so unrelated simulation requests pay no
    prompt or retrieval cost.
    """
    route_modules = {
        "paired_data": "paired_public_data",
        "literature": "literature_curation",
        "reference_campaign": "reference_campaign",
    }
    selected = [route_modules[workflow]] if workflow in route_modules else []
    structure_elements = set(structure_elements)
    rare = _elements(context_text, structure_elements)
    if rare or _RARE_WORDS.search(context_text):
        selected.append("rare_earth_mof")
    elif (
        structure_elements & _MAGNETIC_ELEMENTS
        or _MAGNETIC.search(context_text)
        or _MAGNETIC_FORMULA.search(context_text)
        or _MAGNETIC_NAMES.search(context_text)
    ):
        selected.append("correlated_magnetism")

    module_dir = Path(__file__).parent / "modules"
    result = {}
    for name in selected:
        path = module_dir / f"{name}.md"
        try:
            result[name] = path.read_text(encoding="utf-8")
        except OSError:
            continue
    return result
