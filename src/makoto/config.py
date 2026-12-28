"""Which model each agent uses, read from the environment or a .env file."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from makoto.errors import MakotoError

AGENTS = ("reader", "engineer", "auditor", "lead")
KEY_NAMES = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
}
_OTHER_NAMES = {"google": "google_genai", "gemini": "google_genai"}
_PROVIDER_BY_PREFIX = {"gemini": "google_genai", "claude": "anthropic", "gpt": "openai"}


class ConfigError(MakotoError):
    pass


@dataclass(frozen=True)
class ModelChoice:
    provider: str
    name: str
    api_key: str | None = field(repr=False)  # never shown, not even in a traceback

    def __str__(self) -> str:
        return f"{self.provider}:{self.name}"


@dataclass(frozen=True)
class Config:
    models: dict[str, ModelChoice]  # one for each of AGENTS
    requests_per_minute: float | None


def load_config(env_file: Path = Path(".env"), environment: Mapping[str, str] = os.environ):
    """Read the settings. The environment wins over the file.

    Keys are passed on directly and not added to the environment, so that programs Makoto starts
    don't inherit them.
    """
    settings = {**_read_env_file(env_file), **{k: v for k, v in environment.items() if v}}
    default = settings.get("MAKOTO_MODEL", "")
    models = {}
    for agent in AGENTS:
        text = settings.get(f"MAKOTO_{agent.upper()}_MODEL") or default
        if not text:
            raise ConfigError(
                "No model is set. Copy .env.example to .env, then fill in MAKOTO_MODEL and a key."
            )
        models[agent] = _choose(text, settings)
    return Config(models, _requests_per_minute(settings.get("MAKOTO_REQUESTS_PER_MINUTE", "")))


def _choose(text: str, settings: Mapping[str, str]) -> ModelChoice:
    provider, separator, name = text.partition(":")
    if not separator:
        name = text
        matches = [p for prefix, p in _PROVIDER_BY_PREFIX.items() if text.startswith(prefix)]
        if not matches:
            raise ConfigError(f"Write the model {text!r} as provider:model.")
        provider = matches[0]
    provider = _OTHER_NAMES.get(provider, provider)
    key_name = KEY_NAMES.get(provider)
    key = settings.get(key_name) if key_name else None
    if key_name and not key:
        raise ConfigError(f"The model {provider}:{name} needs {key_name} to be set in .env.")
    return ModelChoice(provider, name, key)


def _requests_per_minute(text: str) -> float | None:
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        value = 0
    if not 0 < value < 100_000:
        raise ConfigError("MAKOTO_REQUESTS_PER_MINUTE must be a number above 0.")
    return value


def _read_env_file(path: Path) -> dict[str, str]:
    """Read NAME=value lines. Comments, empty values and `export` are allowed."""
    if not path.is_file():
        return {}
    settings = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        if not separator or name.startswith("#"):
            continue
        value = value.strip()
        if value[:1] in ("'", '"'):
            value = value[1:].partition(value[0])[0]
        else:
            value = value.partition(" #")[0].strip()
        if value and not value.startswith("#"):
            settings[name.strip()] = value
    return settings
