import pytest

from alloy_rag.units import normalize_unit, to_gold_unit

OK = {"unit_assumed": False, "unit_error": False}


def test_a_value_in_gpa_is_converted_to_a_gold_unit_in_mpa():
    value, flags = to_gold_unit(0.412, "GPa", "megapascal")
    assert value == pytest.approx(412.0)
    assert flags == OK


def test_the_percent_sign_and_the_word_percent_are_the_same_unit():
    assert to_gold_unit(21.0, "%", "percent") == (pytest.approx(21.0), OK)
    assert to_gold_unit(21.0, "percent", "percent") == (pytest.approx(21.0), OK)


def test_a_percent_answer_converts_to_a_dimensionless_gold_value():
    # A strain-hardening exponent of 0.4 may come back as 40 %.
    assert to_gold_unit(40.0, "%", "dimensionless") == (pytest.approx(0.4), OK)


@pytest.mark.parametrize("spelling", ["HV", "Hv", "hv", "HV0.2", "HV 10"])
def test_every_spelling_of_vickers_hardness_reads_as_hv(spelling):
    assert to_gold_unit(350.0, spelling, "HV") == (pytest.approx(350.0), OK)


def test_vickers_hardness_converts_to_megapascal_through_the_litxbench_definition():
    # litxbench defines 1 HV as 9.807 MPa.
    value, _ = to_gold_unit(100.0, "HV", "megapascal")
    assert value == pytest.approx(980.7)


@pytest.mark.parametrize("spelling", ["μm", "µm", "um", "micron", "microns"])
def test_every_spelling_of_micrometre_converts(spelling):
    assert to_gold_unit(25.5, spelling, "micrometer") == (pytest.approx(25.5), OK)


@pytest.mark.parametrize("spelling", ["g/cm3", "g/cm^3", "g/cm³", "g cm-3", "g·cm−3", "g cm^-3"])
def test_every_spelling_of_grams_per_cubic_centimetre_converts(spelling):
    assert to_gold_unit(7.9, spelling, "gram / centimeter ** 3") == (pytest.approx(7.9), OK)


@pytest.mark.parametrize("spelling", ["MPa·m^1/2", "MPa m^1/2", "MPa·m1/2", "MPa√m", "MPa m0.5", "MPa·m^0.5"])
def test_every_spelling_of_fracture_toughness_converts(spelling):
    assert to_gold_unit(200.0, spelling, "megapascal * meter ** 0.5") == (pytest.approx(200.0), OK)


def test_lengths_temperatures_and_times_convert():
    assert to_gold_unit(500.0, "nm", "micrometer") == (pytest.approx(0.5), OK)
    assert to_gold_unit(1173.15, "K", "degree_Celsius") == (pytest.approx(900.0), OK)
    assert to_gold_unit(900.0, "°C", "degree_Celsius") == (pytest.approx(900.0), OK)
    assert to_gold_unit(900.0, "℃", "degree_Celsius") == (pytest.approx(900.0), OK)
    assert to_gold_unit(2.0, "h", "minute") == (pytest.approx(120.0), OK)


@pytest.mark.parametrize("missing", [None, "", "  "])
def test_a_missing_unit_is_taken_to_be_the_gold_unit_and_flagged(missing):
    value, flags = to_gold_unit(412.0, missing, "megapascal")
    assert value == 412.0
    assert flags == {"unit_assumed": True, "unit_error": False}


@pytest.mark.parametrize("unit", ["furlongs", "µm", "not a unit", "((", "10^6"])
def test_a_unit_that_cannot_be_read_or_converted_gives_no_value_and_a_unit_error(unit):
    value, flags = to_gold_unit(412.0, unit, "megapascal")
    assert value is None
    assert flags == {"unit_assumed": False, "unit_error": True}


def test_normalize_unit_only_rewrites_what_pint_cannot_read():
    assert normalize_unit("MPa") == "MPa"
    assert normalize_unit("g/cm3") == "g/cm**3"
    assert normalize_unit("MJ m-2") == "MJ m**-2"
    assert normalize_unit("HV0.5") == "HV"


@pytest.mark.parametrize("unit", ["V vs. Ag/AgCl", "V vs SCE", "V (SCE)", "V(Ag/AgCl)", "V (SHE)", "V (RHE)"])
def test_a_reference_electrode_after_a_potential_is_dropped(unit):
    assert to_gold_unit(-0.25, unit, "volt") == (pytest.approx(-0.25), OK)


def test_a_potential_in_millivolts_against_a_reference_electrode_converts():
    assert to_gold_unit(-250.0, "mV vs. SCE", "volt") == (pytest.approx(-0.25), OK)
