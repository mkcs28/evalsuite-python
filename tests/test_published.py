"""Worked examples with published answers: each value below is printed in the cited source."""

import numpy as np
import pytest

import evalsuite as es

nan = np.nan


def test_krippendorff_alpha_matches_krippendorff_2011():
    # Krippendorff K. Computing Krippendorff's alpha-reliability. 2011 (4 observers, 12 units, missing data):
    # nominal .743, ordinal .815, interval .849, ratio .797.
    ratings = np.array(
        [
            [1, 2, 3, 3, 2, 1, 4, 1, 2, nan, nan, nan],
            [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, nan, 3],
            [nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, nan],
            [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, nan],
        ]
    )
    for level, published in (("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849), ("ratio", 0.797)):
        assert round(es.krippendorff_alpha(ratings, level=level).value, 3) == published


def test_fleiss_kappa_matches_fleiss_1971_worked_example():
    # The widely reproduced worked example (10 subjects, 14 raters, 5 categories): kappa = 0.210.
    table = np.array(
        [
            [0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
            [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7],
        ]
    )  # fmt: skip
    ratings = np.array([np.repeat(np.arange(5), row) for row in table])
    assert round(es.fleiss_kappa(ratings).value, 3) == 0.210


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [(81, 263, 0.2553, 0.3662), (15, 148, 0.0624, 0.1605), (0, 20, 0.0, 0.1611), (1, 29, 0.0061, 0.1718)],
)
def test_wilson_interval_matches_newcombe_1998(k, n, low, high):
    # Newcombe RG. Two-sided confidence intervals for the single proportion. Stat Med. 1998;17:857-872, Table II.
    ci = es.proportion_ci(k, n, method="wilson")
    assert (round(ci.low, 4), round(ci.high, 4)) == (low, high)


def test_roc_auc_matches_hanley_mcneil_1982():
    # Hanley JA, McNeil BJ. Radiology. 1982;143:29-36: CT ratings of 58 normal and 51 abnormal cases, AUC 0.893.
    y = np.r_[np.zeros(58), np.ones(51)]
    rating = np.r_[np.repeat([1, 2, 3, 4, 5], [33, 6, 6, 11, 2]), np.repeat([1, 2, 3, 4, 5], [3, 2, 2, 11, 33])]
    assert round(es.roc_auc(y, rating / 5).value, 3) == 0.893


def test_icc_matches_shrout_fleiss_1979():
    # Shrout PE, Fleiss JL. Psychol Bull. 1979;86(2):420-428, Table 4 (6 targets, 4 judges):
    # ICC(1,1) .17, ICC(2,1) .29, ICC(3,1) .71, ICC(1,4) .44, ICC(2,4) .62, ICC(3,4) .91.
    ratings = np.array(
        [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float
    )
    got = {f.name: round(f.value, 2) for f in es.icc(ratings).forms}
    assert got == {"ICC1": 0.17, "ICC2": 0.29, "ICC3": 0.71, "ICC1k": 0.44, "ICC2k": 0.62, "ICC3k": 0.91}


def test_clopper_pearson_zero_of_ten():
    # Clopper CJ, Pearson ES. Biometrika. 1934: the exact upper limit for 0 of 10 is 1 - 0.025^(1/10) = 0.3085.
    ci = es.proportion_ci(0, 10, method="clopper-pearson")
    assert ci.low == 0.0 and round(ci.high, 4) == 0.3085
