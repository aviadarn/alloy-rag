import pytest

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


def test_html_entities_become_plain_text():
    assert normalize_markdown("glide of &lt;110&gt; dislocations, Bei &amp; Wu\n") == (
        "glide of <110> dislocations, Bei & Wu\n"
    )
    # Inside math too: "$x &gt; 0.25$" is "x>0.25".
    assert normalize_inline("as $x &gt; 0.25$ grows") == "as x>0.25 grows"


def test_no_backslash_survives():
    # Escaped braces are real braces: {111} is a family of crystal planes.
    assert normalize_inline("dislocations on  $\\{111\\}$  planes") == "dislocations on {111} planes"
    assert normalize_inline("$\\{111\\} \\gamma // \\{110\\} \\delta$") == "{111}γ//{110}δ"
    # Math spacing commands (\, \; \ ) are dropped like any other space inside math.
    assert normalize_inline("a rate of $5 \\times 10^{-4} \\, \\mathrm{s}^{-1}$ .") == "a rate of 5×10-4 s-1."
    assert normalize_inline("$\\Omega\\ =\\frac{a}{b}$") == "Ω=(a)/(b)"
    assert normalize_inline("$a = 5.114\\AA$ ,\\;b") == "a=5.114 Å, b"
    assert normalize_inline("$3.201\\,\\text{\\AA}$") == "3.201 Å"
    # A citation written as \lbrack 38\rbrack reads "[38]", like the other citations.
    assert normalize_inline("$c = 4.538\\AA \\lbrack 38\\rbrack$") == "c=4.538 Å[38]"
    # Anything else that is left, such as a backslash before a non-letter, loses the backslash.
    assert "\\" not in normalize_inline("3.203\\Å and x \\\\ y and \\= z")


def test_front_matter_lines_and_email_addresses_are_dropped():
    lines = [
        "## Title of the paper",
        "* Correspondence: someone@uni.edu (S.O.); Tel.: +1-2",
        "Received: 7 October 2018; Accepted: 20 December 2018; Published: 28 December 2018",
        "Received 7 Jul 2015 | Accepted 4 Jan 2016 | Published 2 Feb 2016",
        "Published online: 13 June 2019",
        "Accepted: 14 November 2017",
        "Academic Editor: Hongchao Kou",
        "Citation: Xu, J. Coatings 2019, 9, 16.",
        "Copyright © 2019 Shimaa El-Hadad et al. This is an open access article.",
        "Correspondence should be addressed to Shimaa El-Hadad; shimaam@yahoo.com",
        "KEYWORDS: high-entropy alloy; hardness",
        "Affiliation, Jinan 250022, China; 15053165095@163.com2 School of Materials",
        "Received powders were sieved before 3 runs.",
        "The keywords of this field are strength and ductility.",
    ]
    out = normalize_markdown("\n\n".join(lines))
    assert out == (
        "## Title of the paper\n\n"
        "Affiliation, Jinan 250022, China; School of Materials\n\n"
        "Received powders were sieved before 3 runs.\n\n"
        "The keywords of this field are strength and ductility.\n"
    )


@pytest.mark.parametrize(
    "line",
    [
        "Conflicts of Interest: The authors declare no conflict of interest.",
        "Author Contributions: Conceptualization, W.J.; methodology, Y.S.",
        "Data Availability Statement: Data are in the paper.",
        "Funding: This research was funded by a grant.",
        "Acknowledgments: The authors thank the lab.",
        "Informed Consent Statement: Not applicable.",
        "Institutional Review Board Statement: Not applicable.",
        "Declaration of competing interest: None.",
        "Supplementary Materials: The following are available online.",
        "funding: lower case",
    ],
)
def test_inline_back_matter_lines_are_dropped(line):
    out = normalize_markdown(f"First paragraph.\n\n{line}\n\nLast paragraph.\n")
    assert out == "First paragraph.\n\nLast paragraph.\n"


def test_lines_that_only_mention_back_matter_words_are_kept():
    text = "Funding of this work was hard to find.\n\nThe conflict of interest rule applies.\n"
    assert normalize_markdown(text) == text
