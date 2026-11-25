from app.agent.numbers import check_numbers, extract_quantities

PASSAGE = (
    "Total revenue for fiscal 2024 was $1,250.4 million, an increase of 20% compared with "
    "$1,042.0 million in fiscal 2023.\nRobotics Hardware | $940.2 | $812.2 | 16%\n"
    "As of December 31, 2024, we had 3,450 full-time employees."
)
QUOTE = "Robotics Hardware | $940.2 | $812.2 | 16%"


def kinds(text):
    return [(q.kind, q.value) for q in extract_quantities(text)]


def test_extraction_units_and_scales():
    assert kinds("$1.25 billion") == [("amount", 1.25e9)]
    assert kinds("$500M and 3,450 staff") == [("amount", 500e6), ("count", 3450)]
    assert kinds("up 20% or 4.5 percent") == [("percent", 20), ("percent", 4.5)]


def test_years_items_citations_and_small_ints_ignored():
    assert kinds("In fiscal 2024 (FY2023, Item 7) the R-7 robot had 2 versions [E12].") == []


def test_rounded_restatement_passes():
    assert check_numbers("Revenue was $1.25 billion.", [PASSAGE]) == (1, [])
    assert check_numbers("Revenue was about $1.3 billion.", [PASSAGE]) == (1, [])
    assert check_numbers("Revenue was $1,250.4 million.", [PASSAGE]) == (1, [])


def test_wrong_number_is_caught():
    assert check_numbers("Revenue was $1.4 billion.", [PASSAGE]) == (1, ["$1.4 billion"])
    assert check_numbers("Revenue grew 25%.", [PASSAGE]) == (1, ["25%"])
    assert check_numbers("Acme had 3,500 employees.", [PASSAGE])[1] == ["3,500"]


def test_precision_matters():
    # "$1.25 billion" allows +/-0.005bn; 1,250.4m is fine but 1,262m would not be.
    assert check_numbers("Revenue was $1.26 billion.", [PASSAGE])[1] == ["$1.26 billion"]


def test_table_numbers_without_scale_match_millions():
    assert check_numbers("Hardware revenue was $940.2 million.", [PASSAGE]) == (1, [])


def test_derived_growth_from_quote():
    # 940.2 / 812.2 - 1 = 15.76% -> "15.8%" is derived, not stated.
    assert check_numbers("Hardware grew 15.8%.", [PASSAGE], [QUOTE]) == (1, [])
    assert check_numbers("Hardware grew 18%.", [PASSAGE], [QUOTE])[1] == ["18%"]
