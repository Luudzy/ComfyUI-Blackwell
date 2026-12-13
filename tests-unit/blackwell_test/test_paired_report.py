from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "blackwell"))
from paired_report import exclusion, distribution  # noqa: E402
from recover_dm import stages  # noqa: E402


def row(face, eye):
    def stage(n):
        return {"refined": n, "detector": str(n) if n else "(no detections)"}
    return {"face": stage(face), "eye": stage(eye), "total": 44.3, "server_s": 44.0}


@pytest.mark.parametrize("counts", [(0, 0), (1, 0), (0, 1), (1, 1), (1, 2)])
def test_only_matched_work(counts):
    r = row(*counts)
    assert exclusion(r, row(*counts)) is None
    assert exclusion(r, row(counts[0], counts[1] + 1)) == "refinement mismatch"


def test_detected_without_refinement_and_delayed_client():
    r = row(1, 0)
    s = row(1, 0)
    s["eye"]["detector"] = "1 eye"
    assert exclusion(r, s) == "detection without verified refinement"
    s["total"] += 20
    assert exclusion(r, s) == "client/server gap over 1 s"
    assert distribution([1])["iqr_s"] is None


def test_require_decode_after_crop():
    log = "0: 640x448 1 face, 10ms\nsegment upscale for xxx -> (832, 1216)\n24/24\n0: 640x448 (no detections), 11ms"
    with pytest.raises(ValueError):
        stages(log)
    a, b = stages(log.replace("24/24", "24/24\n[Impact Pack] vae decoded"))
    assert a["crops"] == [[832, 1216]]
    assert b["refined"] == 0


def test_no_instrumented_speedup():
    assert exclusion(row(1, 2), dict(row(1, 2), instrumented=True)) == "synchronized diagnostics"


def test_require_last_step_for_each_crop():
    from recover_dm import verify_sampling
    graph = {key: {"inputs": {"steps": n}} for key, n in zip(("2", "24", "44"), (20, 16, 10))}
    log = ("20/20\n0: 640x448 (no detections), 10ms\n0: 640x448 2 eyes, 12ms\n"
           + "segment upscale for crop -> (216, 512)\n10/10\n[Impact Pack] vae decoded\n" * 2)
    assert verify_sampling(log, graph)[1]["refined"] == 2
    for partial in (log.replace("10/10", "9/10", 1), log.replace("20/20", "120/200")):
        with pytest.raises(ValueError):
            verify_sampling(partial, graph)


def test_explicit_daily_keeps_reference_and_cache_scope():
    from paired_v2 import workflow, DAILY, REFERENCE
    template = Path(__file__).resolve().parents[2] / "benchmarks/blackwell/v5-reference.json"
    base = workflow(template, "BALANCED")
    experimental = workflow(template, "GUARD_KF", steps=DAILY)
    for g, expected in ((base, REFERENCE), (experimental, DAILY)):
        assert tuple(g[i]["inputs"]["steps"] for i in ("2", "24", "44")) == expected
    assert base["44"] == dict(experimental["44"], inputs=dict(experimental["44"]["inputs"], steps=16))
    assert all(experimental[n]["inputs"]["model"] == ["guard-" + n, 0] for n in ("2", "24"))
    assert workflow(template, "BALANCED") == base
    with pytest.raises(ValueError):
        workflow(template, "BALANCED", steps=(20, 16, 0))


def test_nested_diagnostic_does_not_double_count():
    from stage_report import summarize
    events = [dict(op=op, parent=parent, seconds=duration, exclusive=exclusive, gc_total=0.1)
              for op, parent, duration, exclusive in [
                  ("KSAMPLER.sample", "CFGGuider.sample", 4, 4),
                  ("CFGGuider.sample", None, 5, 1),
                  ("tiled_scale", None, 1, 1),
                  ("_encode_image", None, 2, 2)]]
    result = summarize(events, 10)
    assert result["unassigned_s"] == 2
    assert result["other_than_sampling_s"] == 6
    with pytest.raises(ValueError):
        summarize(events[1:], 10)


def test_streaming_full_png_deltas(tmp_path):
    from native_report import deltas
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    pixels = Image.new("RGB", (17, 129))
    meta = PngInfo()
    meta.add_text("prompt", "retained")
    pixels.save(a, pnginfo=meta)
    pixels.save(b, pnginfo=meta, compress_level=1)
    assert deltas(a, b)["changed_channels"] == 0
    pixels.putpixel((16, 128), (0, 1, 2))
    pixels.save(b, pnginfo=meta)
    result = deltas(a, b)
    assert result["changed_channels"] == 2 and result["over_one"] == 1
    pixels.save(b)
    with pytest.raises(ValueError):
        deltas(a, b)


def test_trt_preserves_sampling_and_switches_only_upscale():
    from paired_v2 import workflow, DAILY
    template = Path(__file__).resolve().parents[2] / "benchmarks/blackwell/v5-reference.json"
    baseline = workflow(template, "HYPERSPEED", steps=DAILY)
    for profile in ("TRT_KF", "TRT_STREAM"):
        graph = workflow(template, profile, steps=DAILY)
        assert graph["19"]["class_type"] == "BlackwellTrtUpscale"
        graph["19"]["class_type"] = "ImageUpscaleWithModel"
        assert baseline == graph
