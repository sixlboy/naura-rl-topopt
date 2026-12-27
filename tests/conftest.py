import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from naura_topopt.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config("configs/demo_2d.yaml")


@pytest.fixture(scope="session")
def small_cfg():
    from naura_topopt.config import RunConfig
    return RunConfig(**{**load_config("configs/demo_2d.yaml").model_dump(),
                        "geometry": {"nx": 17, "ny": 13}})
