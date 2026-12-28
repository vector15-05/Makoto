import pytest

from makoto.schemas import ExperimentCode, RunMode
from makoto.state import Settings
from makoto.store import RunStore, StoreError


@pytest.fixture
def store(tmp_path):
    return RunStore.create(tmp_path / "runs", paper="p", text="t", settings=Settings())


def code(prepare):
    return ExperimentCode(prepare_script=prepare, experiment_script="e", notes="")


@pytest.mark.parametrize(
    "run_id", ["../x", "..", ".", "", "/etc", "a/b", "a\\b", "a\n", "A", "-a", "a\0"]
)
def test_run_ids_cannot_name_other_folders(tmp_path, run_id):
    with pytest.raises(StoreError, match="not a valid run ID"):
        RunStore.open(tmp_path, run_id)


def test_unknown_run(tmp_path):
    with pytest.raises(StoreError, match="no run called"):
        RunStore.open(tmp_path, "missing")


def test_a_changed_prepare_script_gets_its_own_data(store):
    first, same, changed = (store.data_dir(code(text)) for text in ("a", "a", "b"))
    assert first == same != changed
    first.mkdir(parents=True)
    assert not store.data_is_ready(first)
    store.mark_data_ready(first)
    assert store.data_is_ready(first) and not store.data_is_ready(changed)


def test_results_are_kept_away_from_generated_code(store, make_result):
    store.write_code(1, code("a"))
    store.save_result(make_result())
    assert store.load_result(1, RunMode.FULL, 0) == make_result()
    assert store.load_result(1, RunMode.FULL, 1) is None
    visible = [store.work_dir(1), store.out_dir(1, RunMode.FULL, 0), store.data_dir(code("a"))]
    saved = store._result(1, RunMode.FULL, 0)
    assert not any(saved.is_relative_to(folder) for folder in visible)


def test_new_code_clears_what_an_interrupted_try_left(store, make_result):
    store.write_code(1, code("a"))
    store.save_result(make_result())
    store.write_code(1, code("b"))
    assert store.load_result(1, RunMode.FULL, 0) is None
    assert (store.work_dir(1) / "prepare.py").read_text() == "b"


def test_events_survive_a_line_cut_short(store):
    store.log_event("one")
    with (store.path / "events.jsonl").open("a") as file:
        file.write('{"step": "tw')
    store.log_event("three")
    assert [event["step"] for event in store.events()] == ["one", "three"]
