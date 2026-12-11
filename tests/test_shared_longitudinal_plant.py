"""Moving the identified plant must preserve the existing harness behavior."""
from pathlib import Path
import json
import pytest
from control.longitudinal_plant import PointMassPlant


@pytest.mark.parametrize(
    "case",
    json.loads((Path(__file__).parent / "fixtures/longitudinal_plant_witness.json").read_text())[
        "cases"
    ],
    ids=lambda x: x["name"],
)
def test_identified_plant_matches_pre_extraction_witness(case):
    plant = PointMassPlant(**case["kwargs"])
    speed = case["initial_speed"]
    for row in case["rows"]:
        speed = plant.step(speed, row["throttle"], row["brake"], row["grade"], row["dt"])
        assert speed == pytest.approx(row["speed"], abs=1e-12)
        assert plant.last_throttle_effective == pytest.approx(row["effective"], abs=1e-12)
        assert plant.last_clamp_active == row["clamped"]
