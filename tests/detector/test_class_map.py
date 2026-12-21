"""Name-based class mapping."""
from inertis.config import load_pipeline_config
from inertis.detect.yolo_track import resolve_classes

DETRAC = {0: "car", 1: "van", 2: "truck", 3: "bus", 4: "motorcycle", 5: "bicycle"}
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck"}


def test_detrac_names_map_by_name():
    cfg = load_pipeline_config()
    ids, names = resolve_classes(DETRAC, cfg)
    assert ids == [0, 1, 2, 3, 4, 5]
    assert names == {0: "car", 1: "car", 2: "truck", 3: "bus", 4: "motorcycle", 5: "bicycle"}
    four = {"car", "truck", "bus"}
    assert {n for n in names.values() if n in four} == four
    # two-wheelers keep their names -> Stage 8 'unsupported vehicle type' path
    assert names[4] == "motorcycle" and names[5] == "bicycle"
    assert set(names.values()) <= set(cfg["detector"]["vehicle_classes"])


def test_old_coco_weights_unchanged():
    cfg = load_pipeline_config()
    ids, names = resolve_classes(COCO, cfg)
    assert ids == sorted(cfg["detector"]["classes"])
    assert names == {int(k): v for k, v in cfg["detector"]["class_names"].items()}


def test_no_model_names_falls_back_to_config():
    cfg = load_pipeline_config()
    ids, names = resolve_classes(None, cfg)
    assert ids == list(cfg["detector"]["classes"])


def test_van_uses_car_mass_range():
    import yaml
    from inertis.config import ROOT
    phys = yaml.safe_load((ROOT / "config" / "physics.yaml").read_text(encoding="utf-8"))
    cfg = load_pipeline_config()
    mapped = cfg["detector"]["class_map_by_name"]["van"]
    assert mapped == ("van" if "van" in phys["mass_range_kg"] else "car")
