import pytest

from makoto.config import AGENTS, ConfigError, load_config


@pytest.fixture
def load(tmp_path):
    def call(text="", **environment):
        path = tmp_path / ".env"
        path.write_text(text)
        return load_config(path, environment)

    return call


def test_one_model_for_every_agent(load):
    config = load("GOOGLE_API_KEY=k\nMAKOTO_MODEL=google_genai:gemini-x\n")
    assert set(config.models) == set(AGENTS)
    assert {str(choice) for choice in config.models.values()} == {"google_genai:gemini-x"}
    assert config.models["lead"].api_key == "k"
    assert config.requests_per_minute is None


def test_an_agent_can_have_its_own_model(load):
    config = load(
        "GOOGLE_API_KEY=g\nANTHROPIC_API_KEY=a\nMAKOTO_MODEL=google:gemini-x\n"
        "MAKOTO_ENGINEER_MODEL=anthropic:claude-x\n"
    )
    assert str(config.models["engineer"]) == "anthropic:claude-x"
    assert config.models["engineer"].api_key == "a"
    assert str(config.models["reader"]) == "google_genai:gemini-x"


@pytest.mark.parametrize("name", ["gemini-x", "google:gemini-x", "gemini:gemini-x"])
def test_common_ways_to_name_a_google_model(load, name):
    assert (
        str(load(MAKOTO_MODEL=name, GOOGLE_API_KEY="k").models["lead"]) == "google_genai:gemini-x"
    )


def test_file_format(load):
    config = load(
        "# comment\n\nexport GOOGLE_API_KEY='k=1#2'  # note\n"
        'MAKOTO_MODEL = "gemini-x"\nMAKOTO_LEAD_MODEL=\nMAKOTO_REQUESTS_PER_MINUTE=3 # free\n'
    )
    assert config.models["lead"].api_key == "k=1#2"
    assert config.requests_per_minute == 3


def test_environment_wins_over_the_file(load):
    config = load("GOOGLE_API_KEY=file\nMAKOTO_MODEL=gemini-x", GOOGLE_API_KEY="environment")
    assert config.models["lead"].api_key == "environment"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "No model is set"),
        ("MAKOTO_MODEL=gemini-x", "GOOGLE_API_KEY"),
        ("MAKOTO_MODEL=mystery", "provider:model"),
        ("MAKOTO_MODEL=gemini-x\nGOOGLE_API_KEY=k\nMAKOTO_REQUESTS_PER_MINUTE=0", "above 0"),
        ("MAKOTO_MODEL=gemini-x\nGOOGLE_API_KEY=k\nMAKOTO_REQUESTS_PER_MINUTE=nan", "above 0"),
        ("MAKOTO_MODEL=gemini-x\nGOOGLE_API_KEY=k\nMAKOTO_REQUESTS_PER_MINUTE=few", "above 0"),
    ],
)
def test_problems_are_explained(load, text, message):
    with pytest.raises(ConfigError, match=message):
        load(text)


def test_keys_are_not_shown(load):
    config = load("GOOGLE_API_KEY=secret\nMAKOTO_MODEL=gemini-x")
    assert "secret" not in repr(config) and "secret" not in str(config.models["lead"])
