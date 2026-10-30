from scripts.formal_report_values import (
    expected_formal_macros,
    parse_formal_macros,
    render_formal_macros,
    validate_formal_macros,
)


def test_validate_formal_macros_rejects_stale_mosek_time():
    errors = validate_formal_macros(
        {"MosekMainTime": "43.24"},
        {"MosekMainTime": "51.075743"},
    )

    assert errors == [
        "MosekMainTime: expected 51.075743, got 43.24"
    ]


def test_formal_macros_round_trip_from_comparison_rows():
    rows = [
        {
            "method": "mosek",
            "wall_s": "51.075743",
            "ci95_low": "48.029303",
            "ci95_high": "54.122183",
            "obj": "-6.9999402690e-01",
            "obj_gap": "0.0000000000e+00",
            "max_violation": "2.4550000000e-08",
        },
        {
            "method": "original_cuosqp",
            "wall_s": "1.439759e+02",
            "obj": "2.7361758662e+03",
            "obj_gap": "3.9100000000e+03",
            "max_violation": "2.4490000000e+03",
        },
        {
            "method": "structured_cuosqp",
            "wall_s": "1.911757",
            "ci95_low": "1.648316",
            "ci95_high": "2.175198",
            "obj": "-6.9999600086e-01",
            "obj_gap": "2.8200000000e-06",
            "max_violation": "1.4210000000e-14",
        },
    ]

    expected = expected_formal_macros(rows)
    rendered = render_formal_macros(expected)

    assert expected["MosekMainTime"] == "51.075743"
    assert expected["MosekMainViolation"] == r"2.455\times10^{-8}"
    assert expected["OriginalMainTime"] == "143.975900"
    assert expected["OriginalMainObj"] == r"2.736175866\times10^{3}"
    assert expected["StructuredMainGap"] == r"2.820\times10^{-6}"
    assert expected["StructuredVsMosekRatio"] == "26.72"
    assert expected["StructuredVsMosekRatioLow"] == "22.08"
    assert expected["StructuredVsMosekRatioHigh"] == "32.83"
    assert parse_formal_macros(rendered) == expected
