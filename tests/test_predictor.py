import pytest
from polygen.common import write_json
from polygen.models.predictor import PropertyOracle
from polygen.chemistry.features import features

def test_features_and_rejected_oracle(tmp_path):
    assert features("*CC*").shape == (522,)
    write_json(tmp_path / "manifest.json", {"eligible_properties": []})
    oracle = PropertyOracle(tmp_path)
    with pytest.raises(ValueError, match="rejected"):
        oracle.predict(["*CC*"], ["Tg"])
