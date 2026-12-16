import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from askhr.settings import Settings  # noqa: E402


@pytest.fixture(scope="session")
def policy_dir(tmp_path_factory):
    """Fresh copy of the sample PDFs generated into a temp dir."""
    import generate_sample_pdfs as gen

    out = tmp_path_factory.mktemp("policies")
    gen.OUT = out
    for name, spec in gen.POLICIES.items():
        gen.build(name, spec)
    return out


@pytest.fixture(scope="session")
def settings(policy_dir, tmp_path_factory) -> Settings:
    return Settings(
        policy_dir=policy_dir,
        index_dir=tmp_path_factory.mktemp("index"),
        llm_provider="offline",
        embedding_provider="hashing",
    )


@pytest.fixture(scope="session")
def app(settings):
    from askhr.rag import AskHR

    return AskHR.from_settings(settings, force_rebuild=True)
