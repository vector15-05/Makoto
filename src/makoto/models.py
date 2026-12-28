"""Call the models: one place for rate limits, retries, usage and checking answers."""

import time
from collections.abc import Callable
from typing import Any, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import ModelError as ProviderError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import BaseModel

from makoto.config import Config, ModelChoice
from makoto.errors import MakotoError

RETRY_WAITS_SECONDS = (20, 40, 80, 160)
MAX_CORRECTIONS = 2
TIMEOUT_SECONDS = 300

Answer = TypeVar("Answer", bound=BaseModel)


class ModelCallError(MakotoError):
    """A model could not be used. Never counted as an attempt of the Engineer."""


class ModelClient:
    def __init__(
        self,
        config: Config,
        *,
        record: Callable[..., None],
        notify: Callable[[str], None] = lambda message: None,
        create: Callable[[ModelChoice], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.record = record
        self.notify = notify
        self.create = create or create_model
        self.sleep = sleep
        # Shared by all agents, because providers count requests for the whole project.
        rate = config.requests_per_minute
        self.limiter = InMemoryRateLimiter(requests_per_second=rate / 60) if rate else None

    def ask(self, agent: str, system: str, request: str, schema: type[Answer]) -> Answer:
        """Get an answer that fits `schema`, letting the model correct an invalid one."""
        choice = self.config.models[agent]
        model = self.create(choice).with_structured_output(schema, include_raw=True)
        messages = [SystemMessage(system), HumanMessage(request)]
        for _ in range(1 + MAX_CORRECTIONS):
            answer = self._call(agent, choice, model, messages)
            if answer["parsed"] is not None:
                return schema.model_validate(answer["parsed"])
            problem = str(answer["parsing_error"] or "The answer was empty.")[:2000]
            messages += [
                AIMessage(answer["raw"].text or "(no text)"),
                HumanMessage(f"That answer was not valid. Fix this and answer again:\n{problem}"),
            ]
        raise ModelCallError(
            f"{choice} gave the {agent.title()} {1 + MAX_CORRECTIONS} invalid answers in a row."
        )

    def _call(self, agent: str, choice: ModelChoice, model: Any, messages: list) -> dict:
        for wait in (*RETRY_WAITS_SECONDS, None):
            if self.limiter:
                self.limiter.acquire()
            start = time.monotonic()
            try:
                answer = model.invoke(messages)
            except ProviderError as error:
                message = _without_key(str(error), choice)
                self.record("model_error", agent=agent, error=type(error).__name__)
                daily = "perday" in message.lower().replace(" ", "").replace("_", "")
                if daily or wait is None or not getattr(error, "is_retryable", False):
                    hint = " The daily limit is used up. Resume the run tomorrow." if daily else ""
                    raise ModelCallError(f"{choice} failed.{hint}\n{message[:600]}") from None
                self.notify(f"{choice} is busy or limited. Trying again in {wait} seconds")
                self.sleep(wait)
                continue
            usage = answer["raw"].usage_metadata or {}
            self.record(
                "model_call",
                agent=agent,
                model=str(choice),
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                duration_seconds=round(time.monotonic() - start, 3),
            )
            return answer
        raise AssertionError("unreachable: the last try returns or raises")


def create_model(choice: ModelChoice) -> Any:
    key = {"api_key": choice.api_key} if choice.api_key else {}
    try:
        # Retries are done here instead, so that each one is counted by the rate limiter.
        return init_chat_model(
            choice.name,
            model_provider=choice.provider,
            max_retries=0,
            timeout=TIMEOUT_SECONDS,
            **key,
        )
    except ImportError:
        extra = choice.provider.replace("_", "-")
        raise ModelCallError(
            f"Support for {choice.provider} is not installed. Run: uv sync --extra {extra}"
        ) from None
    except ValueError as error:
        message = _without_key(str(error), choice)
        raise ModelCallError(f"{choice} can't be used: {message[:300]}") from None


def _without_key(text: str, choice: ModelChoice) -> str:
    return text.replace(choice.api_key, "[key]") if choice.api_key else text
