import torch

from climatereconstructionai.utils.evaluation import physical_constraint_scores


def test_tmin_tmax_violation_detected():
    # 4x4 grid: 4 cells have tmin > tmax, rest are fine
    tmax = torch.full((1, 4, 4), 300.0)
    tmin = torch.full((1, 4, 4), 290.0)
    tmin[0, :2, :2] = 310.0  # 4 violating cells out of 16
    output = torch.stack([tmax, tmin], dim=1)  # (1, 2, 4, 4)
    scores = physical_constraint_scores(output, ["t2max", "t2min"])
    assert "tmin_gt_tmax" in scores
    assert abs(scores["tmin_gt_tmax"] - 4.0 / 16.0) < 1e-6


def test_no_tmin_tmax_violation():
    tmax = torch.full((1, 4, 4), 300.0)
    tmin = torch.full((1, 4, 4), 290.0)
    output = torch.stack([tmax, tmin], dim=1)
    scores = physical_constraint_scores(output, ["t2max", "t2min"])
    assert scores["tmin_gt_tmax"] == 0.0


def test_dewpoint_above_midpoint_detected():
    # tmax=310, tmin=290 -> midpoint=300; td=305 in 2 of 4 cells -> 0.5
    tmax = torch.full((1, 2, 2), 310.0)
    tmin = torch.full((1, 2, 2), 290.0)
    td = torch.full((1, 2, 2), 295.0)
    td[0, 0, 0] = 305.0
    td[0, 0, 1] = 310.0
    output = torch.stack([tmax, tmin, td], dim=1)  # (1, 3, 2, 2)
    scores = physical_constraint_scores(output, ["t2max", "t2min", "dewpoint"])
    assert "td_gt_tmid" in scores
    assert abs(scores["td_gt_tmid"] - 0.5) < 1e-6


def test_dewpoint_below_midpoint_no_violation():
    tmax = torch.full((1, 2, 2), 310.0)
    tmin = torch.full((1, 2, 2), 290.0)
    td = torch.full((1, 2, 2), 280.0)  # below midpoint 300
    output = torch.stack([tmax, tmin, td], dim=1)
    scores = physical_constraint_scores(output, ["t2max", "t2min", "dewpoint"])
    assert scores["td_gt_tmid"] == 0.0


def test_nan_cells_are_excluded():
    tmax = torch.full((1, 2, 2), 300.0)
    tmin = torch.full((1, 2, 2), 310.0)  # all violate
    tmax[0, 0, 0] = float("nan")
    tmin[0, 0, 0] = float("nan")
    output = torch.stack([tmax, tmin], dim=1)
    scores = physical_constraint_scores(output, ["t2max", "t2min"])
    # 3 valid cells, all violate -> 1.0
    assert abs(scores["tmin_gt_tmax"] - 1.0) < 1e-6


def test_missing_channels_returns_empty():
    output = torch.randn(1, 2, 4, 4)
    scores = physical_constraint_scores(output, ["tas", "tp"])
    assert scores == {}


def test_only_tmax_tmin_without_dewpoint():
    tmax = torch.full((1, 2, 2), 300.0)
    tmin = torch.full((1, 2, 2), 290.0)
    output = torch.stack([tmax, tmin], dim=1)
    scores = physical_constraint_scores(output, ["t2max", "t2min"])
    assert "tmin_gt_tmax" in scores
    assert "td_gt_tmid" not in scores


def test_batch_multiple_samples():
    # batch of 2: first sample has 0 violations, second has all violations
    tmax = torch.full((2, 2, 2), 300.0)
    tmin = torch.full((2, 2, 2), 290.0)
    tmin[1] = 310.0  # second sample all violate
    output = torch.stack([tmax, tmin], dim=1)
    scores = physical_constraint_scores(output, ["t2max", "t2min"])
    # 4 valid cells in sample 0 (0 violations) + 4 in sample 1 (4 violations) = 4/8
    assert abs(scores["tmin_gt_tmax"] - 0.5) < 1e-6


def test_dewpoint_above_t2m_detected():
    # t2m + dewpoint without t2max/t2min: the generic Td <= T check must fire
    t2m = torch.full((1, 2, 2), 290.0)
    td = torch.full((1, 2, 2), 285.0)
    td[0, 0, 0] = 295.0  # 1 of 4 cells violates
    output = torch.stack([t2m, td], dim=1)
    scores = physical_constraint_scores(output, ["t2m", "dewpoint"])
    assert "td_gt_tmid" not in scores  # needs t2max/t2min
    assert abs(scores["td_gt_t"] - 0.25) < 1e-6


def test_dewpoint_equal_t2m_no_violation():
    t2m = torch.full((1, 2, 2), 290.0)
    td = torch.full((1, 2, 2), 290.0)  # Td == T is allowed (RH = 100 %)
    output = torch.stack([t2m, td], dim=1)
    scores = physical_constraint_scores(output, ["t2m", "dewpoint"])
    assert scores["td_gt_t"] == 0.0


def test_td_gt_t_worst_over_temperature_pairs():
    # t2max=310, t2min=290, td=300: Td > Tmin everywhere, Td > Tmax nowhere,
    # Td > midpoint (300) nowhere -> td_gt_t = 1.0 while td_gt_tmid = 0.0
    tmax = torch.full((1, 2, 2), 310.0)
    tmin = torch.full((1, 2, 2), 290.0)
    td = torch.full((1, 2, 2), 300.0)
    output = torch.stack([tmax, tmin, td], dim=1)
    scores = physical_constraint_scores(output, ["t2max", "t2min", "dewpoint"])
    assert scores["td_gt_t"] == 1.0
    assert scores["td_gt_tmid"] == 0.0


def test_dewpoint_aliases_detected():
    t = torch.full((1, 2, 2), 290.0)
    td = torch.full((1, 2, 2), 295.0)
    output = torch.stack([t, td], dim=1)
    scores = physical_constraint_scores(output, ["tas", "tdps"])
    assert scores["td_gt_t"] == 1.0


def test_td_gt_t_nan_cells_excluded():
    t2m = torch.full((1, 2, 2), 290.0)
    td = torch.full((1, 2, 2), 295.0)  # all violate
    t2m[0, 0, 0] = float("nan")
    td[0, 0, 0] = float("nan")
    output = torch.stack([t2m, td], dim=1)
    scores = physical_constraint_scores(output, ["t2m", "dewpoint"])
    # 3 valid cells, all violate -> 1.0
    assert abs(scores["td_gt_t"] - 1.0) < 1e-6
