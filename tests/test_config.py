"""Config loading tests."""

from creditlens.config import get_config


def test_config_loads():
    cfg = get_config()
    assert cfg.random_state == 42
    split = cfg.data.split
    assert abs(split.train + split.val + split.test - 1) < 1e-9
    assert cfg.business.cost_false_negative > cfg.business.cost_false_positive
    assert cfg.paths.raw.is_absolute()
