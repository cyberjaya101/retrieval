"""Tests for config.py defaults."""

import config


def test_defaults_present():
    assert config.OLLAMA_BASE_URL.startswith("http")
    assert config.OLLAMA_MODEL
    assert config.CHROMA_PERSIST_DIR
    assert config.CHUNK_SIZE > 0
    assert config.TOP_K >= 1


def test_examples_dir_exists():
    assert config.EXAMPLES_DIR.is_dir()
