"""Placeholder and config smoke tests for initial CI verification."""

import pytest

from app.config import PipelineConfig


def test_placeholder() -> None:
    """Baseline CI smoke check."""
    assert True


def test_pipeline_config_defaults_and_validation() -> None:
    cfg = PipelineConfig()
    assert cfg.temperature == 0.0
    assert len(cfg.config_hash()) == 12

    with pytest.raises(ValueError):
        PipelineConfig(temperature=0.7)

    with pytest.raises(ValueError):
        PipelineConfig(chunk_overlap=cfg.chunk_size)
