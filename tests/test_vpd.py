import numpy as np
import pytest

from climatereconstructionai.utils.humidity import (
    mean_saturation_vapour_pressure,
    saturation_vapour_pressure,
    vapour_pressure_deficit,
)


def test_saturation_vapour_pressure_fao56_table():
    # FAO-56 Annex 2, Table 2.3
    t = np.array([0.0, 10.0, 20.0, 25.0, 30.0])
    expected = np.array([0.611, 1.228, 2.338, 3.168, 4.243])
    np.testing.assert_allclose(saturation_vapour_pressure(t), expected, atol=1e-3)


def test_fao56_mean_saturation_exceeds_saturation_at_mean():
    # convexity of e0: Eq. 12 >= e0 of the mean temperature
    tmax, tmin = np.array([30.0]), np.array([10.0])
    assert mean_saturation_vapour_pressure(tmax, tmin) > saturation_vapour_pressure(
        0.5 * (tmax + tmin)
    )


def test_vpd_modes_and_clip():
    t, td = np.array([25.0]), np.array([15.0])
    np.testing.assert_allclose(
        vapour_pressure_deficit([t], td),
        saturation_vapour_pressure(t) - saturation_vapour_pressure(td),
    )
    assert vapour_pressure_deficit([np.array([10.0])], np.array([12.0]))[0] == 0.0
    assert vapour_pressure_deficit([np.array([10.0])], np.array([12.0]), clip=False)[0] < 0.0
    with pytest.raises(ValueError):
        vapour_pressure_deficit([t, t, t], td)


def test_dewpoint_depression_keeps_td_below_reference():
    torch = pytest.importorskip("torch")
    from climatereconstructionai.model.temperature_constraints import apply_dewpoint_depression

    torch.manual_seed(0)
    mean = torch.tensor([290.0, 280.0, 278.0])  # tmax, tmin, dewpoint (K)
    std = torch.tensor([7.0, 6.0, 6.5])
    h = torch.randn(4, 1, 3, 8, 8) * 3.0
    out = apply_dewpoint_depression(h, 2, [0, 1], mean, std, scale=5.0)
    phys = out * std.view(1, 1, 3, 1, 1) + mean.view(1, 1, 3, 1, 1)
    t_ref = 0.5 * (phys[:, :, 0] + phys[:, :, 1])
    assert torch.all(phys[:, :, 2] <= t_ref + 1e-4)
    # temperature channels are untouched
    assert torch.equal(out[:, :, :2], h[:, :, :2])
    # gradient reaches the depression channel
    h.requires_grad_(True)
    apply_dewpoint_depression(h, 2, [0, 1], mean, std, 5.0).sum().backward()
    assert h.grad[:, :, 2].abs().sum() > 0


def test_temperature_range_orders_tmin_below_tmax():
    torch = pytest.importorskip("torch")
    from climatereconstructionai.model.temperature_constraints import apply_temperature_range

    torch.manual_seed(0)
    mean = torch.tensor([290.0, 280.0])  # tmax, tmin (K)
    std = torch.tensor([7.0, 6.0])
    h = torch.randn(4, 1, 2, 8, 8) * 3.0
    out = apply_temperature_range(h, 0, 1, mean, std, scale=5.0)
    phys = out * std.view(1, 1, 2, 1, 1) + mean.view(1, 1, 2, 1, 1)
    assert torch.all(phys[:, :, 1] <= phys[:, :, 0] + 1e-4)
    # zero raw output reproduces the climatological means
    zero = apply_temperature_range(torch.zeros(1, 1, 2, 2, 2), 0, 1, mean, std, 5.0)
    assert torch.allclose(zero, torch.zeros_like(zero), atol=1e-5)
    # gradient reaches both channels
    h.requires_grad_(True)
    apply_temperature_range(h, 0, 1, mean, std, 5.0).sum().backward()
    assert h.grad[:, :, 0].abs().sum() > 0 and h.grad[:, :, 1].abs().sum() > 0


def test_range_then_depression_keeps_all_orderings():
    torch = pytest.importorskip("torch")
    from climatereconstructionai.model.temperature_constraints import (
        apply_dewpoint_depression,
        apply_temperature_range,
    )
    from climatereconstructionai.utils.humidity import vapour_pressure_deficit

    torch.manual_seed(1)
    mean = torch.tensor([290.0, 280.0, 278.0])
    std = torch.tensor([7.0, 6.0, 6.5])
    h = torch.randn(4, 1, 3, 8, 8) * 3.0
    h = apply_temperature_range(h, 0, 1, mean, std, 5.0)
    h = apply_dewpoint_depression(h, 2, [0, 1], mean, std, 5.0)
    phys = h * std.view(1, 1, 3, 1, 1) + mean.view(1, 1, 3, 1, 1) - 273.15
    tmax, tmin, td = phys[:, :, 0], phys[:, :, 1], phys[:, :, 2]
    assert torch.all(tmin <= tmax + 1e-4)
    assert torch.all(td <= 0.5 * (tmax + tmin) + 1e-4)
    assert torch.all(vapour_pressure_deficit([tmax, tmin], td, clip=False) >= -1e-6)


def test_bounds_td_t_constraint_in_physical_units():
    torch = pytest.importorskip("torch")
    from climatereconstructionai.model.bounds_scaler import constrain_bounds

    bounds = np.full((2, 2), np.inf)
    bounds[:, 0] = -np.inf
    binder = constrain_bounds(bounds, target_types=["2t", "dewpoint"])
    mean, std = torch.tensor([285.0, 275.0]), torch.tensor([8.0, 5.0])
    # z = 0.5 for both: T = 289 K, Td = 277.5 K -> Td < T, must stay unchanged
    h = torch.full((1, 1, 2, 2, 2), 0.5)
    out = binder.scale(h, mean, std)
    assert torch.allclose(out, h)
    # Td z = 3 -> 290 K > T = 289 K -> clamped to T
    h[:, :, 1] = 3.0
    out = binder.scale(h, mean, std)
    td = out[:, :, 1] * std[1] + mean[1]
    assert torch.allclose(td, torch.full_like(td, 289.0))


def test_vpd_loss_zero_for_perfect_prediction():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from climatereconstructionai import config as cfg
    from climatereconstructionai.loss.derived_losses import VPDLoss

    cfg.data_types = ["tas", "huss", "tmax", "tmin", "dewpoint"]
    cfg.n_target_data = 3
    cfg.out_channels = 3
    cfg.vpd_data_types = ["tmax", "tmin", "dewpoint"]
    cfg.temperature_unit = "K"
    cfg.normalize_data = True
    cfg.precip_log_transform = False
    stats = {"mean": [0, 0, 290.0, 280.0, 278.0], "std": [1, 1, 7.0, 6.0, 6.5]}
    loss = VPDLoss(stats, valid=True)

    gt = torch.randn(2, 3, 4, 4)
    data = {"output": gt.clone(), "gt": gt, "mask": torch.ones(2, 5, 4, 4), "loss_mask": None}
    assert loss(data)["vpd_valid"].item() == pytest.approx(0.0, abs=1e-7)
    data["output"] = gt + 0.5
    assert loss(data)["vpd_valid"].item() > 0.0


def test_dtr_loss_zero_for_perfect_prediction():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from climatereconstructionai import config as cfg
    from climatereconstructionai.loss.derived_losses import DTRLoss

    cfg.data_types = ["tas", "huss", "tmax", "tmin", "dewpoint"]
    cfg.n_target_data = 3
    cfg.out_channels = 3
    cfg.temperature_range = ["tmax", "tmin"]
    cfg.temperature_unit = "K"
    cfg.normalize_data = True
    cfg.precip_log_transform = False
    stats = {"mean": [0, 0, 290.0, 280.0, 278.0], "std": [1, 1, 7.0, 6.0, 6.5]}
    loss = DTRLoss(stats, valid=True)

    gt = torch.randn(2, 3, 4, 4)
    data = {"output": gt.clone(), "gt": gt, "mask": torch.ones(2, 5, 4, 4), "loss_mask": None}
    assert loss(data)["dtr_valid"].item() == pytest.approx(0.0, abs=1e-6)
    out = gt.clone()
    out[:, 0] += 1.0 / 7.0  # Tmax +1 K -> DTR error 1 K
    data["output"] = out
    assert loss(data)["dtr_valid"].item() == pytest.approx(1.0, abs=1e-4)


def test_vpd_from_relative_humidity_fao56_eq19():
    from climatereconstructionai.utils.humidity import vapour_pressure_deficit_from_rh

    tmax, tmin = np.array([30.0]), np.array([10.0])
    es = mean_saturation_vapour_pressure(tmax, tmin)
    np.testing.assert_allclose(vapour_pressure_deficit_from_rh([tmax, tmin], np.array([60.0])), 0.4 * es)
    # RH 0 / 100 give the bounds es / 0
    np.testing.assert_allclose(vapour_pressure_deficit_from_rh([tmax, tmin], np.array([0.0])), es)
    assert vapour_pressure_deficit_from_rh([tmax, tmin], np.array([100.0]))[0] == 0.0
    # single temperature: es = e0(T)
    t = np.array([20.0])
    np.testing.assert_allclose(
        vapour_pressure_deficit_from_rh([t], np.array([50.0])), 0.5 * saturation_vapour_pressure(t)
    )
    # out-of-range RH is clipped to [0, es] unless clip=False
    assert vapour_pressure_deficit_from_rh([t], np.array([105.0]))[0] == 0.0
    assert vapour_pressure_deficit_from_rh([t], np.array([105.0]), clip=False)[0] < 0.0
    assert vapour_pressure_deficit_from_rh([t], np.array([-5.0]))[0] == pytest.approx(
        saturation_vapour_pressure(t)[0]
    )
    with pytest.raises(ValueError):
        vapour_pressure_deficit_from_rh([t, t, t], np.array([50.0]))


def _rh_vpd_loss(cfg, stats):
    from climatereconstructionai.loss.derived_losses import VPDLoss

    cfg.data_types = ["tas", "huss", "2tmax", "2tmin", "2r"]
    cfg.n_target_data = 3
    cfg.out_channels = 3
    cfg.vpd_data_types = ["2tmax", "2tmin", "2r"]
    cfg.vpd_humidity = "relative_humidity"
    cfg.temperature_unit = "K"
    cfg.normalize_data = True
    cfg.precip_log_transform = False
    return VPDLoss(stats, valid=True)


def test_vpd_loss_relative_humidity():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from climatereconstructionai import config as cfg
    from climatereconstructionai.utils.humidity import vapour_pressure_deficit_from_rh

    stats = {"mean": [0, 0, 290.0, 280.0, 70.0], "std": [1, 1, 7.0, 6.0, 15.0]}
    try:
        loss = _rh_vpd_loss(cfg, stats)
        gt = torch.randn(2, 3, 4, 4) * 0.5
        data = {"output": gt.clone(), "gt": gt, "mask": torch.ones(2, 3, 4, 4), "loss_mask": None}
        assert loss(data)["vpd_valid"].item() == pytest.approx(0.0, abs=1e-7)

        # RH +15 % (one std) everywhere -> loss equals the mean |es * 0.15|
        out = gt.clone()
        out[:, 2] += 1.0
        data["output"] = out
        phys = gt * torch.tensor([7.0, 6.0, 15.0]).view(1, 3, 1, 1) + torch.tensor(
            [290.0, 280.0, 70.0]
        ).view(1, 3, 1, 1)
        tmax, tmin = phys[:, 0] - 273.15, phys[:, 1] - 273.15
        es = vapour_pressure_deficit_from_rh([tmax, tmin], torch.zeros_like(tmax), clip=False)
        assert loss(data)["vpd_valid"].item() == pytest.approx((0.15 * es).mean().item(), rel=1e-4)

        # gradient reaches all three channels
        out = gt.clone().requires_grad_(True)
        data["output"] = out + 0.3
        loss(data)["vpd_valid"].backward()
        assert all(out.grad[:, c].abs().sum() > 0 for c in range(3))
    finally:
        cfg.vpd_humidity = "dewpoint"


def test_vpd_loss_rejects_unknown_humidity():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from climatereconstructionai import config as cfg
    from climatereconstructionai.loss.derived_losses import VPDLoss

    cfg.data_types = ["2tmax", "2tmin", "2r"]
    cfg.n_target_data = 3
    cfg.out_channels = 3
    cfg.vpd_data_types = ["2tmax", "2tmin", "2r"]
    cfg.vpd_humidity = "specific_humidity"
    try:
        with pytest.raises(AssertionError):
            VPDLoss(None, valid=True)
    finally:
        cfg.vpd_humidity = "dewpoint"
