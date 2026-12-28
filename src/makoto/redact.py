"""Keep the target number away from the Engineer and Lead (PRD section 8).

Every number in a text is compared with the target by value, so 98.4, 98.40, 98.4% and 0.984
are all caught. Paraphrases ("just over 98%"), rounded values and the matching error rate are not.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from makoto.schemas import AuditReport, HiddenSpec, MetricUnit, PaperSpec, PublicSpec

PLACEHOLDER = "[hidden]"
SHORT_TARGET_DIGITS = 2

# The Engineer needs these exactly as written. Matches are shown to the user at approval instead.
_NOT_SCRUBBED = ("hyperparameters", "metric_name")

_NUMBER = re.compile(
    r"""
    (?<!\d)(?<!\d\.)                                        # not inside a longer number
    (?P<number>
        (?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?   # 98  98.40  1,234.5  9.84e1
      | \.\d+(?:[eE][+-]?\d+)?                                  # .984
    )
    (?!\d)(?!\.\d)                                          # nor a version such as 98.4.1
    (?P<unit>\s?(?:%|(?:percent|pct|pp)\b))?
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class LiteralMatch:
    line: int
    code: str


def scrub(text: str, hidden: HiddenSpec, unit: MetricUnit) -> str:
    """Replace every form of the target in free text."""
    parts, position = [], 0
    for start, end in _find_target(text, hidden, unit):
        parts += [text[position:start], PLACEHOLDER]
        position = end
    return "".join([*parts, text[position:]])


def redact_spec(spec: PaperSpec) -> PublicSpec:
    """The only version of the spec that may be sent to the Engineer or Lead."""
    data = spec.public.model_dump(mode="json")
    kept = {field: data[field] for field in _NOT_SCRUBBED}
    scrubbed = scrub_data(data, spec.hidden, spec.public.metric_unit)
    return PublicSpec.model_validate({**scrubbed, **kept})


def redact_audit(audit: AuditReport, hidden: HiddenSpec, unit: MetricUnit) -> AuditReport:
    """The only version of an audit that may be sent to the Engineer or Lead.

    Evidence quotes the Engineer's own code, so blanking out just the number would point straight
    at the target. Evidence containing it is withheld as a whole.
    """
    data = audit.model_dump(mode="json")
    for issue in data["issues"]:
        if _contains_target(issue["evidence"], hidden, unit):
            issue["evidence"] = "[evidence withheld]"
    return AuditReport.model_validate(scrub_data(data, hidden, unit))


def find_target_literals(code: str, hidden: HiddenSpec, unit: MetricUnit) -> list[LiteralMatch]:
    """Lines of code containing the target. A flag for the Auditor, not proof of cheating."""
    return [
        LiteralMatch(line=number, code=line.strip())
        for number, line in enumerate(code.splitlines(), start=1)
        if _contains_target(line, hidden, unit)
    ]


def is_short_target(target: float) -> bool:
    """Whether the target has so few digits that it is likely to match unrelated numbers."""
    digits = _to_decimal(target).normalize().as_tuple().digits
    return len(digits) <= SHORT_TARGET_DIGITS


def approval_warnings(spec: PaperSpec) -> list[str]:
    """Redaction problems the user should know about before approving a spec."""
    hidden, unit = spec.hidden, spec.public.metric_unit
    warnings = []
    if is_short_target(hidden.target_value):
        warnings.append(
            f"The target {hidden.target_value:g} is short, so hiding it may also remove "
            "unrelated numbers from the text the Engineer sees."
        )
    warnings += [
        f"The hyperparameter {item.name!r} has the same value as the target. "
        "It will not be hidden from the Engineer."
        for item in spec.public.hyperparameters
        if _contains_target(f"{item.name} {item.value}", hidden, unit)
    ]
    if _contains_target(spec.public.metric_name, hidden, unit):
        warnings.append("The metric name contains the target. It will not be hidden.")
    return warnings


def _contains_target(text: str, hidden: HiddenSpec, unit: MetricUnit) -> bool:
    return next(_find_target(text, hidden, unit), None) is not None


def _find_target(text: str, hidden: HiddenSpec, unit: MetricUnit) -> Iterator[tuple[int, int]]:
    # Signs are ignored, because "-" is just as often a hyphen or a range.
    target = abs(_to_decimal(hidden.target_value))
    forms = [target]
    if unit is MetricUnit.PERCENT:
        forms.append(target / 100)
    elif unit is MetricUnit.FRACTION:
        forms.append(target * 100)

    for match in _NUMBER.finditer(text):
        number = match["number"]
        if number.isdecimal() and not match["unit"]:
            # A whole number joined to letters is a name or size: ResNet18, 3x3, 98M.
            before, after = text[: match.start()][-1:], text[match.end() :][:1]
            if before.isalpha() or after.isalpha():
                continue
        try:
            value = Decimal(number.replace(",", ""))
        except InvalidOperation:  # an absurdly large exponent
            continue
        if value in forms:
            yield match.span()


def scrub_data(value: Any, hidden: HiddenSpec, unit: MetricUnit) -> Any:
    """Scrub every string in JSON-like data."""
    if isinstance(value, str):
        return scrub(value, hidden, unit)
    if isinstance(value, list):
        return [scrub_data(item, hidden, unit) for item in value]
    if isinstance(value, dict):
        return {key: scrub_data(item, hidden, unit) for key, item in value.items()}
    return value


def _to_decimal(number: float) -> Decimal:
    # Going through repr gives the number as written (98.4), not its binary approximation.
    return Decimal(repr(number))
