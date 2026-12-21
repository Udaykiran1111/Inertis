import json
import pathlib

import pytest
import yaml
from jsonschema import Draft202012Validator

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"
NAMES = ["trajectory", "collision_event", "handoff", "tracks", "replay"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", NAMES)
def test_schema_is_valid(name):
    Draft202012Validator.check_schema(load(SCHEMAS / f"{name}.json"))


@pytest.mark.parametrize("name", NAMES)
def test_example_validates(name):
    schema = load(SCHEMAS / f"{name}.json")
    example = load(SCHEMAS / "examples" / f"{name}.example.json")
    Draft202012Validator(schema).validate(example)


def test_handoff_rejects_fault_fields():
    schema = load(SCHEMAS / "handoff.json")
    example = load(SCHEMAS / "examples" / "handoff.example.json")
    example["fault_percent"] = 80
    assert list(Draft202012Validator(schema).iter_errors(example))


def test_handoff_requires_exact_disclaimer():
    schema = load(SCHEMAS / "handoff.json")
    example = load(SCHEMAS / "examples" / "handoff.example.json")
    example["disclaimer"] = "something else"
    assert list(Draft202012Validator(schema).iter_errors(example))
    del example["disclaimer"]
    assert list(Draft202012Validator(schema).iter_errors(example))


def test_configs_load():
    pipeline = yaml.safe_load((ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    physics = yaml.safe_load((ROOT / "config" / "physics.yaml").read_text(encoding="utf-8"))
    assert pipeline["detector"]["tracker"] == "bytetrack.yaml"
    assert pipeline["trajectory"]["savgol_window"] % 2 == 1
    assert physics["surface"]["default"] == "dry"
    assert physics["vehicles"]["motorcycle"]["path"] == "separation_slide"
    assert physics["vehicles"]["bicycle"]["path"] == "separation_slide"
    assert physics["vehicles"]["car"]["path"] == "rigid_body"


def test_package_imports():
    import inertis

    assert inertis.__version__


@pytest.mark.parametrize("field", ["var_speed_mps2", "var_heading_deg2"])
def test_trajectory_requires_speed_and_heading_variance(field):
    schema = load(SCHEMAS / "trajectory.json")
    example = load(SCHEMAS / "examples" / "trajectory.example.json")
    del example["vehicles"][0]["points"][0][field]
    assert list(Draft202012Validator(schema).iter_errors(example))


@pytest.mark.parametrize("field", ["var_speed_mps2", "var_heading_deg2"])
def test_trajectory_rejects_negative_variance(field):
    schema = load(SCHEMAS / "trajectory.json")
    example = load(SCHEMAS / "examples" / "trajectory.example.json")
    example["vehicles"][0]["points"][0][field] = -1.0
    assert list(Draft202012Validator(schema).iter_errors(example))


def _replay():
    return load(SCHEMAS / "replay.json"), load(SCHEMAS / "examples" / "replay.example.json")


def _ranges(obj):
    """Yield every [lo, hi] range in a replay document (keys ending in _range_s/_kg/_m)."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if (key.endswith(("range_s", "range_kg")) or key in ("length_m", "width_m", "height_m", "range")) and isinstance(val, list):
                yield key, val
            else:
                yield from _ranges(val)
    elif isinstance(obj, list):
        for item in obj:
            yield from _ranges(item)


@pytest.mark.parametrize("where", ["top", "vehicle", "scene"])
def test_replay_rejects_fault_fields(where):
    schema, example = _replay()
    target = {"top": example, "vehicle": example["vehicles"][0], "scene": example["scene"]}[where]
    target["fault_percent"] = 80
    assert list(Draft202012Validator(schema).iter_errors(example))


@pytest.mark.parametrize("key", ["disclaimer", "render_rule"])
def test_replay_requires_exact_constants(key):
    schema, example = _replay()
    example[key] = "something else"
    assert list(Draft202012Validator(schema).iter_errors(example))
    del example[key]
    assert list(Draft202012Validator(schema).iter_errors(example))


@pytest.mark.parametrize("cls", ["motorcycle", "bicycle"])
def test_replay_rejects_two_wheeler_class(cls):
    schema, example = _replay()
    example["vehicles"][0]["class"] = cls
    assert list(Draft202012Validator(schema).iter_errors(example))


def test_replay_template_requires_its_parameters():
    schema, example = _replay()
    del example["scene"]["parameters"]["branch_angle_deg"]
    assert list(Draft202012Validator(schema).iter_errors(example))


def test_replay_scene_param_needs_source():
    schema, example = _replay()
    del example["scene"]["parameters"]["main_lane_count"]["source"]
    assert list(Draft202012Validator(schema).iter_errors(example))


def test_replay_estimate_status_matches_range():
    schema, example = _replay()
    v = example["vehicles"][0]
    v["pre_impact_speed_mps"] = {"range": [8.0, 9.0], "status": "insufficient input quality"}
    assert list(Draft202012Validator(schema).iter_errors(example))
    v["pre_impact_speed_mps"] = {"range": None, "status": "estimated"}
    assert list(Draft202012Validator(schema).iter_errors(example))


def test_replay_point_needs_source_flag():
    schema, example = _replay()
    example["vehicles"][0]["points"][0]["source"] = "interpolated"
    assert list(Draft202012Validator(schema).iter_errors(example))


def test_replay_example_ranges_ordered():
    _, example = _replay()
    found = list(_ranges(example))
    assert found
    for key, (lo, hi) in found:
        assert lo <= hi, key


def test_replay_scene_template_optional_auto_source():
    """Decision T: an automatic scene validates without a template; a template source needs a template."""
    schema = load(SCHEMAS / "replay.json")
    example = load(SCHEMAS / "examples" / "replay.example.json")
    sc = example["scene"]
    example["scene"] = {"source": "auto_ground_plane", "ground_plane": sc["ground_plane"],
                        "ground_texture": {"kind": "median_background", "path": "tex.png",
                                           "extent_xy_m": [0, 0, 10, 10], "m_per_px": 0.05}}
    Draft202012Validator(schema).validate(example)
    bad = json.loads(json.dumps(example))
    bad["scene"]["source"] = "template"
    with pytest.raises(Exception):
        Draft202012Validator(schema).validate(bad)
    bad2 = json.loads(json.dumps(example))
    bad2["scene"]["template"] = "four_way"                       # template without scene_file / parameters
    with pytest.raises(Exception):
        Draft202012Validator(schema).validate(bad2)
