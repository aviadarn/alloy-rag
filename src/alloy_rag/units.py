"""Convert an answer's value into the gold unit, so that 0.412 GPa can be compared with a gold value of 412 MPa.

pint reads the units, through the unit registry of litxbench. That registry also defines Vickers hardness
(1 HV = 9.807 MPa), so a hardness given in GPa still converts. pint already reads most spellings, such as "MPa",
"%", "µm", "um", "micron", "°C", "K" and "h". A few spellings that papers use are rewritten first, such as "g/cm3",
"HV0.2" and "MPa√m". A reference electrode after a potential, as in "V vs. SCE", is dropped.
"""

import re
from tokenize import TokenError

from litxbench.core.units import ureg
from pint.errors import PintError

# A reference electrode after a potential, which is not part of the unit: "V vs. Ag/AgCl", "V vs SCE", "V (SCE)".
REFERENCE_ELECTRODE = re.compile(r"\s*(?:\(?\bvs\b\.?\s.*|\((?:SCE|Ag/AgCl|SHE|RHE)\))$")
# Vickers hardness in any case, with or without its test load: "HV", "Hv", "HV0.2" and "HV 10" all mean HV.
VICKERS = re.compile(r"hv\s*[\d.]*", re.IGNORECASE)
# Characters that pint does not read, and what it reads in their place. A space means "multiply" to pint.
SYMBOLS = {"·": "*", "⋅": "*", "−": "-", "℃": "degC", "√m": " m**0.5"}
# A square root written as a power after a unit: "m^1/2", "m^(1/2)" and "m1/2" all become "m**0.5".
HALF_POWER = re.compile(r"(?<=[A-Za-z])\^?\(?1/2\)?")
# A power written straight after a unit, with no "^": "cm3" becomes "cm**3", and "m-2" becomes "m**-2".
BARE_POWER = re.compile(r"(?<=[A-Za-z])(-?\d+(?:\.\d+)?)")


def to_gold_unit(value: float, unit: str | None, gold_unit: str) -> tuple[float | None, dict]:
    """Return the value converted into gold_unit, and two flags that say how the unit was handled.

    unit_assumed: the answer gave no unit (None or blank), so the value is taken to be in the gold unit already.
    unit_error: the unit cannot be read, or it measures something else (a length for a strength, say). The value
        is then None, so the answer is scored as wrong.
    """
    if unit is None or not unit.strip():
        return value, {"unit_assumed": True, "unit_error": False}
    try:
        converted = ureg.Quantity(value, normalize_unit(unit)).to(gold_unit).magnitude
    except (PintError, ValueError, TokenError):
        # pint raises ValueError for a number inside a unit, such as "10^6", and TokenError for "((".
        return None, {"unit_assumed": False, "unit_error": True}
    return float(converted), {"unit_assumed": False, "unit_error": False}


def normalize_unit(unit: str) -> str:
    """Rewrite a unit as papers spell it into a form pint reads. A unit pint already reads comes back unchanged."""
    text = REFERENCE_ELECTRODE.sub("", " ".join(unit.split()))
    if VICKERS.fullmatch(text):
        return "HV"
    for symbol, replacement in SYMBOLS.items():
        text = text.replace(symbol, replacement)
    text = HALF_POWER.sub("**0.5", text)
    return BARE_POWER.sub(r"**\1", text)
