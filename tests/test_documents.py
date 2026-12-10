from datetime import date

import pytest

from coach_rag.documents import build_documents, classify_workout
from coach_rag.loader.intervals_json import LoaderError, load_athlete_data, load_documents


def test_one_chunk_per_record(docs, athlete_data):
    kinds = [d.kind for d in docs]
    assert kinds.count("workout") == len(athlete_data.activities)
    assert kinds.count("wellness") == len(athlete_data.wellness)
    assert kinds.count("shoe") == 2 and kinds.count("goal") == 1 and kinds.count("note") == 1
    assert len({d.id for d in docs}) == len(docs), "ids must be unique"


def test_workout_metadata_and_text(docs):
    tempo = next(d for d in docs if d.id == "workout:i3")
    assert tempo.date == date(2026, 11, 26)
    assert tempo.metadata["workout_type"] == "tempo"
    assert tempo.metadata["distance_km"] == 12.0
    assert tempo.metadata["pace"] == "4:45"
    assert "12.0 km" in tempo.text and "Racer" in tempo.text


def test_undated_docs_and_wellness_metadata(docs):
    shoe = next(d for d in docs if d.id == "shoe:g1")
    assert shoe.date is None and shoe.metadata["distance_km"] == 800.0
    well = next(d for d in docs if d.id == "wellness:2026-11-28")
    assert well.metadata["sleep_h"] == 7.0 and "HRV" in well.text


@pytest.mark.parametrize(
    "name,desc,km,expected",
    [
        ("Track 6x800m", "", 10, "intervals"),
        ("Morning Run", "", 24, "long"),
        ("Easy run", "windy along the river", 10, "easy"),  # "along" must not mean "long"
        ("Morning Run", "recovery shakeout", 5, "recovery"),
    ],
)
def test_classify_workout(name, desc, km, expected):
    assert classify_workout(name, desc, km) == expected


def test_loader_reads_folder(data_dir, docs):
    data = load_athlete_data(data_dir)
    assert len(data.activities) == 5
    assert [d.id for d in load_documents(data_dir)] == [d.id for d in docs]


def test_loader_errors(tmp_path):
    with pytest.raises(LoaderError):
        load_athlete_data(tmp_path / "missing")
    (tmp_path / "activities.json").write_text("{not json")
    with pytest.raises(LoaderError):
        load_athlete_data(tmp_path)


def test_synthetic_dataset_is_deterministic(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parent.parent / "data" / "generate.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    gen.generate(tmp_path / "a")
    gen.generate(tmp_path / "b")
    for f in ("activities.json", "wellness.json", "gear.json"):
        assert (tmp_path / "a" / f).read_text() == (tmp_path / "b" / f).read_text()
    assert len(build_documents(load_athlete_data(tmp_path / "a"))) > 200
