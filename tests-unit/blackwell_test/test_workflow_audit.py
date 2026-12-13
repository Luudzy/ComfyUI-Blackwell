import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks", "blackwell"))
import workflow_audit as wa  # noqa: E402


def graph(swapped=False):
    pos_id, neg_id = ("5", "3") if swapped else ("3", "5")
    return {
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "x", "clip": ["22", 1]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "x", "clip": ["22", 1]}},
        "2": {"class_type": "KSampler", "inputs": {"positive": [pos_id, 0], "negative": [neg_id, 0]}},
        "24": {"class_type": "FaceDetailer", "inputs": {"positive": [pos_id, 0], "negative": [neg_id, 0]}},
        "44": {"class_type": "FaceDetailer", "inputs": {"positive": ["30", 0], "negative": [neg_id, 0]}},
        "30": {"class_type": "ConditioningSetArea", "inputs": {"conditioning": [pos_id, 0]}},
    }


@pytest.mark.parametrize("swapped", [False, True])
def test_prompts_follow_the_links_not_the_ids(swapped):
    api = graph(swapped)
    wa.assign_prompts(api, "good", "bad quality")
    pos_id = api["2"]["inputs"]["positive"][0]
    neg_id = api["2"]["inputs"]["negative"][0]
    assert api[pos_id]["inputs"]["text"] == "good"
    assert api[neg_id]["inputs"]["text"] == "bad quality"
    for node in ("24", "44"):  # detailers use the same roles, including through a conditioning node
        assert api[node]["inputs"]["negative"][0] == neg_id


def test_an_encoder_used_for_both_roles_is_rejected():
    api = graph()
    api["2"]["inputs"]["negative"] = ["3", 0]
    assert wa.audit(api)
    with pytest.raises(SystemExit):
        wa.assign_prompts(api, "a", "b")


def test_fix_inverted_swaps_only_when_the_texts_are_reversed():
    api = graph(swapped=True)
    api["3"]["inputs"]["text"], api["5"]["inputs"]["text"] = "masterpiece, anime", wa.NEGATIVE
    assert wa.fix_inverted(api)
    assert api["5"]["inputs"]["text"] == "masterpiece, anime"
    assert not wa.fix_inverted(copy.deepcopy(api))

@pytest.mark.parametrize("use_dict", [True, False])
def test_ui_reroute_into_multi_encoder_and_paired_conditioning(use_dict):
    api = graph(True)
    api["a:42"] = api.pop("5")
    api["extra"] = copy.deepcopy(api["a:42"])
    ui = {"nodes": [{"id": "a:42", "type": "CLIPTextEncode"},
                    {"id": 77, "type": "Reroute", "inputs": [{"link": "z"}]}],
          "links": [["z", "a:42", 0], ["q", 77, 0]]}
    if use_dict:
        ui["links"] = [dict(id=k, origin_id=n, origin_slot=s) for k, n, s in ui["links"]]
    api["mix"] = {"class_type": "ConditioningCombine", "inputs": {
        "conditioning_1": wa.ui_sources(ui)("q"), "conditioning_2": ["extra", 0]}}
    api["pair"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
        "positive": ["mix", 0], "negative": [3, 0]}}
    api["30"]["inputs"]["conditioning"] = ["pair", 0]
    for k in ("2", "24", "44"):
        api[k]["inputs"].update(positive=["30", 0], negative=["pair", 1])
    wa.assign_prompts(api, "blurry background", "watermark")
    assert not wa.problems(api)
    assert [api[n]["inputs"]["text"] for n in ("a:42", "extra", "3")] == ["blurry background", "blurry background", "watermark"]
    api["44"]["inputs"]["negative"] = ["pair", 0]
    assert wa.problems(api)


@pytest.mark.parametrize("ref", [["invalid", 0], ["30", 0], ["3", 7], None])
def test_bad_conditioning_never_partially_sanitizes(ref):
    api = graph()
    api["30"]["inputs"]["conditioning"] = ref
    saved = copy.deepcopy(api)
    with pytest.raises(SystemExit):
        wa.assign_prompts(api, "positive", "negative")
    assert api == saved


def test_runner_detects_exact_benchmark_negative_without_printing_prompts():
    api = graph()
    api["3"]["inputs"]["text"] = wa.NEGATIVE
    assert wa.problems(api)
    assert wa.NEGATIVE not in str(wa.problems(api))

@pytest.mark.parametrize("fields", [["auto"], [1, "auto"], [-1, "RGB (3 channels)"], [9, "RGBA (4 channels)"]])
def test_save_widgets_keep_channels_and_compression_separate(fields):
    node = wa.benchmark_png(["not-published", "png", "8-bit", "sRGB", *fields])
    assert node["filename_prefix"] == "bw"
    assert node["format.channels"] == fields[-1]
    assert node.get("format.compression_level") == (fields[0] if len(fields) == 2 else None)


@pytest.mark.parametrize("fields", [[True, "auto"], [10, "auto"], ["auto", 1], [0], ["auto", "extra"]])
def test_unrecognized_save_layout_fails_closed(fields):
    with pytest.raises(ValueError):
        wa.benchmark_png(["name", "png", "8-bit", "sRGB", *fields])
