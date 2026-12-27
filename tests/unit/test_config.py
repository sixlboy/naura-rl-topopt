import pytest
from naura_topopt.config import load_config, RunConfig


def test_load_demo():
    c = load_config("configs/demo_2d.yaml")
    assert c.geometry.nx == 41
    assert c.physics.target_T == 320.0


def test_merge():
    c = load_config("configs/demo_2d.yaml", "configs/simp_mma.yaml")
    assert c.geometry.nx == 61
    assert c.simp.volume_fraction == 0.45


def test_bad_file():
    with pytest.raises(FileNotFoundError):
        load_config("does_not_exist.yaml")


def test_extra_key_rejected():
    with pytest.raises(Exception):
        RunConfig(geometry={"nx": 21, "bogus_key": 1})
