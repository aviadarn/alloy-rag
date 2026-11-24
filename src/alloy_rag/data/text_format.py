"""One plain-markdown format for both gold (OCR with LaTeX) and distractor (XML) papers."""

import re

_DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_MATH_SPAN = re.compile(r"(\s*)\$([^$]+)\$")
# Wrappers that keep only their content: \mathrm{X}, \text{X}, \bar{X}, _{X}, ^{X}.
_WRAPPER = re.compile(r"\\(?:mathrm|mathbf|mathit|text|bar|overline|dot)\{([^{}]*)\}|[_^]\{([^{}]*)\}")
_BARE_GROUP = re.compile(r"(?<![\\\w_^}])\{([^{}]*)\}")
_TAG = re.compile(r"\\tag\{([^{}]*)\}")
# A table separator such as "| --- |" must keep its hyphens.
_DOUBLE_HYPHEN = re.compile(r"(?<!-)--(?!-)")
_LEFTOVER_COMMAND = re.compile(r"\\+([A-Za-z]+)")
_FRACTION = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
_SQRT = re.compile(r"\\sqrt\{([^{}]*)\}")
_MATH_SYMBOLS = {
    r"\circ": "°",
    r"\pm": "±",
    r"\times": "×",
    r"\%": "%",
    r"\sim": "~",
    r"\approx": "≈",
    r"\geq": "≥",
    r"\leq": "≤",
    r"\propto": "∝",
    r"\prime": "′",
    r"\dagger": "†",
    r"\perp": "⊥",
    r"\sum": "Σ",
    r"\left": "",
    r"\right": "",
    r"\alpha": "α",
    r"\delta": "δ",
    r"\Delta": "Δ",
    r"\theta": "θ",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\kappa": "κ",
    r"\Phi": "Φ",
    r"\Omega": "Ω",
    r"\varepsilon": "ε",
}
_GREEK = [
    "α",
    "β",
    "γ",
    "δ",
    "ε",
    "ζ",
    "η",
    "θ",
    "ι",
    "κ",
    "λ",
    "μ",
    "ν",
    "ξ",
    "π",
    "ρ",
    "σ",
    "τ",
    "υ",
    "φ",
    "χ",
    "ψ",
    "ω",
]
_GREEK_UPPER = ["Γ", "Δ", "Θ", "Λ", "Ξ", "Π", "Σ", "Φ", "Ψ", "Ω"]
_MATH_SYMBOLS.update(
    {
        "\\" + name: letter
        for name, letter in zip(
            [
                "alpha",
                "beta",
                "gamma",
                "delta",
                "epsilon",
                "zeta",
                "eta",
                "theta",
                "iota",
                "kappa",
                "lambda",
                "mu",
                "nu",
                "xi",
                "pi",
                "rho",
                "sigma",
                "tau",
                "upsilon",
                "phi",
                "chi",
                "psi",
                "omega",
            ],
            _GREEK,
        )
    }
)
_MATH_SYMBOLS.update(
    {
        "\\" + name: letter
        for name, letter in zip(
            ["Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi", "Omega"], _GREEK_UPPER
        )
    }
)
_MATH_SYMBOLS.update({r"\AA": "Å", r"\cdot": "·"})
# Longest command first, so that \varepsilon is not read as another command's prefix.
_SYMBOL = re.compile("|".join(re.escape(c) for c in sorted(_MATH_SYMBOLS, key=len, reverse=True)))
_UNITS = ("min", "h", "s", "°C", "K", "μm", "nm", "mm", "MPa", "GPa", "HV")
# Only a fixed unit list is spaced off a number, so "Al0.5CoCrFeNi" stays intact.
_NUMBER_UNIT = re.compile(r"(?<=\d)(" + "|".join(_UNITS) + r")(?![A-Za-z])")
_SPACE_BEFORE_PUNCT = re.compile(r" +([.,;:)])")
_HEADING = re.compile(r"^#{1,6}[ \t]*(.*?)[ \t]*$")
# A single-character subscript such as "Cr_8" or "Al_0.5CoCrFeNi" that the OCR left outside math.
_UNDERSCORE_SUBSCRIPT = re.compile(r"([A-Za-z\)])_(\d+(?:\.\d+)?)")
_REFERENCES = re.compile(r"^(\d+\.?\s*)?references?$", re.IGNORECASE)


def _unwrap(text: str) -> str:
    """Replace \\mathrm{X}, _{X}, ^{X} and bare {X} groups by X, innermost braces first."""
    previous = None
    while previous != text:
        previous = text
        inner = None
        while inner != text:
            inner = text
            text = _WRAPPER.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), text)
            text = _FRACTION.sub(r"(\1)/(\2)", text)
            text = _TAG.sub(r" (\1)", text)
            text = _SQRT.sub(r"√(\1)", text)
        text = _BARE_GROUP.sub(r"\1", text)
    return text


def _math_to_plain(math: str) -> str:
    math = _unwrap("".join(math.split()))
    math = _SYMBOL.sub(lambda m: _MATH_SYMBOLS[m.group()], math)
    math = math.replace("{", "").replace("}", "")
    return _NUMBER_UNIT.sub(r" \1", math)


def _replace_math(match: re.Match[str]) -> str:
    space, math = match.groups()
    plain = _math_to_plain(math)
    # A sub- or superscript attaches to the word before it.
    attached = math.lstrip().startswith(("_{", "^{"))
    return plain if attached else space + plain


def _clean(text: str) -> str:
    text = _DISPLAY_MATH.sub(lambda m: f"\n\n{_math_to_plain(m.group(1))}\n\n", text)
    text = _MATH_SPAN.sub(_replace_math, text)
    text = _unwrap(text)
    text = _DOUBLE_HYPHEN.sub("–", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = _SYMBOL.sub(lambda m: _MATH_SYMBOLS[m.group()], text)
    # Fallback: drop the backslash of any remaining \command (also OCR garbage outside math).
    text = _LEFTOVER_COMMAND.sub(r"\1", text)
    text = _UNDERSCORE_SUBSCRIPT.sub(r"\1\2", text)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text)


def normalize_inline(text: str) -> str:
    """Turn LaTeX spans into plain text and collapse all whitespace to single spaces."""
    return _clean(" ".join(text.split())).strip()


def _normalize_line(line: str) -> str | None:
    """Return the cleaned line, or None when the line must be dropped."""
    line = line.strip()
    if line.startswith("|"):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        return "| " + " | ".join(cells) + " |"
    heading = _HEADING.match(line)
    if heading:
        return f"## {heading.group(1)}" if heading.group(1) else None
    return line


def normalize_markdown(text: str) -> str:
    """Convert paper markdown to the shared format (see the module docstring)."""
    out: list[str] = []
    for raw in _clean(text).splitlines():
        heading = _HEADING.match(raw.strip())
        if heading and _REFERENCES.match(heading.group(1)):
            break
        line = _normalize_line(raw)
        if line is None:
            continue
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip() + "\n"
