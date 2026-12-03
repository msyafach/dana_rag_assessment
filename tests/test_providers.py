import pytest

from rag.config import Settings
from rag.providers import available_providers, get_llm


def test_available_providers_depends_on_keys():
    assert available_providers(Settings(google_api_key=None, deepseek_api_key=None)) == ["ollama"]
    s = Settings(google_api_key="g", deepseek_api_key="d")
    assert available_providers(s) == ["ollama", "gemini", "deepseek"]


@pytest.mark.parametrize("provider", ["gemini", "deepseek"])
def test_missing_key_raises(provider):
    s = Settings(google_api_key=None, deepseek_api_key=None)
    with pytest.raises(ValueError):
        get_llm(provider, settings=s)


def test_ollama_factory_builds_without_network():
    llm = get_llm("ollama", "some-model", settings=Settings())
    assert llm.model == "some-model"
