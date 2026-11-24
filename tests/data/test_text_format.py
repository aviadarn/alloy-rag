from alloy_rag.data.text_format import normalize_inline, normalize_markdown


def test_inline_latex_to_plain():
    assert normalize_inline("CoCrFeNiMo $_{0.2}$  High Entropy") == "CoCrFeNiMo0.2 High Entropy"
    assert (
        normalize_inline("annealed at  $700^{\\circ}\\mathrm{C}$  for  $72\\mathrm{h}$ .")
        == "annealed at 700 °C for 72 h."
    )
    assert normalize_inline("$\\mathrm{CoCrFeNiMo_{0.2}}$") == "CoCrFeNiMo0.2"
    assert normalize_inline("CoCrFeNiMo_{0.2} HEA") == "CoCrFeNiMo0.2 HEA"
    assert normalize_inline("the  $\\sigma$  phase, $3.7\\mu \\mathrm{m}$, $55.6\\%$") == "the σ phase, 3.7 μm, 55.6%"
    assert normalize_inline("700--1000 °C") == "700–1000 °C"


def test_headings_tables_references():
    md = "#\n\n# Title\n\n### 3.1. Results\n\n|  a | b  |\n| --- | --- |\n|  1 |  2  |\n\n# References\n1. Foo"
    out = normalize_markdown(md)
    assert out.startswith("## Title")
    assert "## 3.1. Results" in out
    assert "| a | b |" in out and "| 1 | 2 |" in out
    assert "References" not in out and "Foo" not in out


def test_symbols_and_leftover_commands_lose_the_backslash():
    assert normalize_inline("$\\gamma$ and $\\Sigma$") == "γ and Σ"
    assert normalize_inline("1.5 \\AA") == "1.5 Å"
    assert normalize_inline("$\\overline{x}$") == "x"
    assert normalize_inline("$\\dot{x}$") == "x"
    assert normalize_inline("the \\lnci value") == "the lnci value"


def test_single_character_underscore_subscripts_lose_the_underscore():
    assert normalize_inline("the Cr_8 phase") == "the Cr8 phase"
    assert normalize_inline("Al_0.5CoCrFeNi") == "Al0.5CoCrFeNi"
    assert normalize_inline("Ni_{36} Ti_6") == "Ni36 Ti6"
    # A name with an underscore but no digit after it is left alone.
    assert normalize_inline("file_name") == "file_name"
