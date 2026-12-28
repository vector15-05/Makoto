import pytest

from makoto.redact import (
    approval_warnings,
    find_target_literals,
    is_short_target,
    redact_audit,
    redact_spec,
    scrub,
)
from makoto.schemas import HiddenSpec, MetricUnit


def clean(text, target=98.4, unit="percent"):
    hidden = HiddenSpec(target_value=target, tolerance=0.1, source_quote_location="Table 2")
    return scrub(text, hidden, MetricUnit(unit))


@pytest.mark.parametrize("unit", ["percent", "fraction"])
@pytest.mark.parametrize(
    "form",
    ["98.4", "98.40", "98.4%", "98.4 %", "98.4 percent", "0.984", ".984", "0.9840", "9.84e1"],
)
def test_every_form_of_the_target_is_hidden(form, unit):
    target = 98.4 if unit == "percent" else 0.984
    assert clean(f"It reaches {form} on the test set.", target, unit) == (
        "It reaches [hidden] on the test set."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We got 98.4.", "We got [hidden]."),
        ("(98.4)", "([hidden])"),
        ("acc=98.4,97.1", "acc=[hidden],97.1"),
        ("97.1,98.4", "97.1,[hidden]"),
        ("acc_98.4", "acc_[hidden]"),
        ("98.4pp and 98.4±0.1", "[hidden] and [hidden]±0.1"),
        ("97.0-98.4", "97.0-[hidden]"),
        ("98.4\n98.4", "[hidden]\n[hidden]"),
    ],
)
def test_target_is_found_next_to_punctuation(text, expected):
    assert clean(text) == expected


@pytest.mark.parametrize(
    "text",
    ["198.4", "98.45", "98.41%", "0.9841", "1.984", "984", "9.84", "98", "v98.4.1", "1.98.4", ""],
)
def test_unrelated_numbers_are_left_alone(text):
    assert clean(text) == text


def test_raw_targets_are_not_converted():
    assert clean("27.5 BLEU, 0.275, 2750", 27.5, "raw") == "[hidden] BLEU, 0.275, 2750"
    assert clean("perplexity 1,234.5", 1234.5, "raw") == "perplexity [hidden]"


def test_whole_number_targets_leave_names_and_sizes_alone():
    text = "ResNet18 with 18M weights and 18x18 inputs"
    assert clean(text, 18) == text
    assert clean("error of 18% or 18", 18) == "error of [hidden] or [hidden]"


def test_huge_exponents_do_not_crash():
    text = "1e99999999999999999999999"
    assert clean(text) == text


def test_redacted_spec_hides_the_target_in_every_text_field(make_spec):
    leak = "about 98.4%"
    spec = make_spec(
        title=leak,
        claim=leak,
        task=leak,
        dataset=leak,
        method=leak,
        evaluation_protocol={"split": leak, "preprocessing": leak, "selection_rule": leak},
        missing_details=[{"detail": leak, "assumption": leak}],
        feasibility_reason=leak,
    )
    redacted = redact_spec(spec)
    assert "98.4" not in redacted.model_dump_json()
    assert redacted.claim == "about [hidden]"


def test_redacted_spec_keeps_hyperparameters_and_metric_name(make_spec):
    spec = make_spec(
        target=0.9,
        unit="fraction",
        metric_name="recall_at_0.9",
        hyperparameters=[{"name": "momentum", "value": "0.9", "source": "stated"}],
    )
    redacted = redact_spec(spec)
    assert redacted.hyperparameters == spec.public.hyperparameters
    assert redacted.metric_name == "recall_at_0.9"


def test_redacted_audit(make_audit):
    issue = {"severity": "blocker", "description": "Prints 98.4", "evidence": "acc = 0.984"}
    spec_hidden = HiddenSpec(target_value=98.4, tolerance=0.1, source_quote_location="Table 2")
    audit = make_audit(passed=False, issues=[issue])
    redacted = redact_audit(audit, spec_hidden, MetricUnit.PERCENT)
    assert redacted.issues[0].description == "Prints [hidden]"
    assert redacted.issues[0].evidence == "[evidence withheld]"


def test_target_literals_in_code(make_spec):
    code = "lr = 0.1\nacc = 0.984\nprint('done')\n    return 98.40  # result\n"
    matches = find_target_literals(code, make_spec().hidden, MetricUnit.PERCENT)
    assert [(match.line, match.code) for match in matches] == [
        (2, "acc = 0.984"),
        (4, "return 98.40  # result"),
    ]


@pytest.mark.parametrize(
    ("target", "short"),
    [(5, True), (0.9, True), (0.98, True), (100.0, True), (98.4, False), (0.984, False)],
)
def test_short_targets(target, short):
    assert is_short_target(target) is short


def test_approval_warnings(make_spec):
    assert approval_warnings(make_spec()) == []
    spec = make_spec(
        target=0.9,
        unit="fraction",
        metric_name="recall_at_0.9",
        hyperparameters=[
            {"name": "momentum", "value": "0.9", "source": "stated"},
            {"name": "learning_rate", "value": "0.01", "source": "stated"},
        ],
    )
    warnings = approval_warnings(spec)
    assert len(warnings) == 3
    assert "short" in warnings[0]
    assert "'momentum'" in warnings[1]
    assert "metric name" in warnings[2]
