"""Atom construction and isotope handling."""

import pytest

from milo import atom


class TestConstruction:
    def test_from_symbol(self):
        a = atom.Atom.from_symbol("C")
        assert a.symbol == "C"
        assert a.atomic_number == 6
        assert a.mass == pytest.approx(12.0)

    def test_from_symbol_is_case_insensitive(self):
        assert atom.Atom.from_symbol("he").symbol == "He"
        assert atom.Atom.from_symbol("HE").atomic_number == 2

    def test_from_atomic_number(self):
        a = atom.Atom.from_atomic_number(8)
        assert a.symbol == "O"
        assert a.mass == pytest.approx(15.9949146, abs=1e-6)

    def test_unknown_symbol_raises(self):
        with pytest.raises(KeyError):
            atom.Atom.from_symbol("Xx")

    @pytest.mark.parametrize("symbol,number", [("H", 1), ("C", 6), ("N", 7), ("O", 8), ("Fe", 26)])
    def test_symbol_and_number_agree(self, symbol, number):
        by_symbol = atom.Atom.from_symbol(symbol)
        by_number = atom.Atom.from_atomic_number(number)
        assert by_symbol.atomic_number == number
        assert by_number.symbol == symbol
        assert by_symbol.mass == pytest.approx(by_number.mass)


class TestChangeMass:
    def test_decimal_string_is_an_exact_mass(self):
        a = atom.Atom.from_symbol("H")
        a.change_mass("2.014")
        assert a.mass == pytest.approx(2.014)
        assert a.mass_number == 2

    def test_integer_string_looks_up_the_isotope(self):
        a = atom.Atom.from_symbol("H")
        a.change_mass("2")
        assert a.mass_number == 2
        # deuterium is 2.0141 amu, not exactly 2
        assert a.mass == pytest.approx(2.0141018, abs=1e-6)

    def test_unknown_isotope_falls_back_to_the_mass_number(self):
        a = atom.Atom.from_symbol("H")
        a.change_mass("9")
        assert a.mass_number == 9
        assert a.mass == pytest.approx(9.0)

    def test_carbon_thirteen(self):
        a = atom.Atom.from_symbol("C")
        a.change_mass("13")
        assert a.mass == pytest.approx(13.00335484, abs=1e-6)
