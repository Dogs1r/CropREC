"""Unit, numerical-calibration, P0/P1 regression, and contract tests for V* & eval pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from src.pipeline.geometry import area, intersection
from src.pipeline.runner import Runner
from src.selectors.base import SelectorInput
from src.selectors.explicit_rules import RuleSelector
from src.selectors.vstar_search import (
    VStarLiteSelector,
    _box_prior_map,
    _relational_field_from_landmarks,
    build_vstar_selector,
    decompose_expression,
    register_vstar_selectors,
    split_4subpatches,
)


class RealisticSigLIPScorer:
    """Deterministic mock scorer operating in realistic SigLIP tabletop range [0.15, 0.27]."""

    def __init__(self, low: float = 0.15, high: float = 0.27):
        self.low = low
        self.high = high

    def metadata(self):
        return {
            "model_source": "realistic_siglip_mock",
            "model_type": "siglip",
            "device": "cpu",
            "dtype": "float32",
            "num_parameters": 203155970,
        }

    def score_views(self, views: list[Image.Image], texts: list[str]) -> np.ndarray:
        span = self.high - self.low
        out = np.zeros((len(views), len(texts)), dtype=np.float32)
        for i, view in enumerate(views):
            arr = np.asarray(view.convert("RGB"), dtype=np.float32) / 255.0
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            red_frac = float(((r > 0.7) & (g < 0.3) & (b < 0.3)).mean())
            blue_frac = float(((b > 0.7) & (r < 0.3) & (g < 0.3)).mean())
            green_frac = float(((g > 0.7) & (r < 0.3) & (b < 0.3)).mean())
            for j, text in enumerate(texts):
                t = text.lower()
                s_red = min(1.0, red_frac * 5.0)
                s_blue = min(1.0, blue_frac * 5.0)
                s_green = min(1.0, green_frac * 5.0)
                if "red" in t and "blue" not in t and "green" not in t:
                    out[i, j] = self.low + span * s_red
                elif "blue" in t and "red" not in t and "green" not in t:
                    out[i, j] = self.low + span * s_blue
                elif "green" in t and "red" not in t and "blue" not in t:
                    out[i, j] = self.low + span * s_green
                elif "red" in t and ("blue" in t or "green" in t):
                    out[i, j] = self.low + span * (0.5 * s_red + 0.5 * max(s_blue, s_green))
                else:
                    out[i, j] = self.low
        return out


class FlatConstantScorer:
    """Returns constant 0.19 for every view & text (exact P0-1 repro for zero visual evidence)."""

    def metadata(self):
        return {"model_source": "flat_019_mock", "model_type": "siglip", "device": "cpu", "dtype": "float32", "num_parameters": 0}

    def score_views(self, views: list[Image.Image], texts: list[str]) -> np.ndarray:
        return np.full((len(views), len(texts)), 0.19, dtype=np.float32)


def _coverage(crop_box: list[int], gt_box: list[int]) -> float:
    return area(intersection(crop_box, gt_box)) / max(1e-12, area(gt_box))


@pytest.mark.parametrize(
    "expr,target,landmarks,rel,binary,ordinal",
    [
        ("the red screwdriver to the left of the white bottle", "red screwdriver", ("white bottle",), "left", True, False),
        ("would you please give me the red square bag containing biscuit", "red square bag containing biscuit", (), None, False, False),
        ("I would like to pick up the rubik's cube", "rubik's cube", (), None, False, False),
        ("I hope to grasp the soap", "soap", (), None, False, False),
        ("will you please bring me the umbrella", "umbrella", (), None, False, False),
        ("the bottle that is to the left of the mug", "bottle", ("mug",), "left", True, False),
        ("get the small blue pen next to the green box", "small blue pen", ("green box",), "near", True, False),
        ("the cup between the red bottle and the blue box", "cup", ("red bottle", "blue box"), "between", True, False),
        ("the white bowl near the left edge", "white bowl", (), "left", False, False),
        ("the second bottle from left", "second bottle from left", (), None, False, True),
        ("the yellow banana on the far right", "yellow banana", (), "right", False, False),
        ("the plastic bottle in the middle", "plastic bottle", (), "center", False, False),
        ("red glue stick", "red glue stick", (), None, False, False),
    ],
)
def test_decompose_expression_roborefit_cases(expr, target, landmarks, rel, binary, ordinal):
    cues = decompose_expression(expr, enable=True)
    assert cues.target_phrase == target
    assert cues.landmark_phrases == landmarks
    assert cues.relation == rel
    assert cues.is_binary_relation is binary
    assert cues.is_ordinal is ordinal


def test_decompose_expression_disabled_preserves_raw_verbatim():
    raw = "Please pick up the red cup to the left of the bottle."
    cues = decompose_expression(raw, enable=False)
    assert cues.target_phrase == raw  # P1-5: zero text cleaning when disabled
    assert cues.full_expr == raw
    assert cues.landmark_phrase is None
    assert cues.landmark_phrases == ()
    assert cues.relation is None


def test_split_4subpatches_aspect_adaptive():
    p_norm = split_4subpatches([0, 0, 640, 480], overlap=0.12)
    p_tall = split_4subpatches([0, 0, 100, 400], overlap=0.1)
    p_wide = split_4subpatches([0, 0, 400, 100], overlap=0.1)
    assert len(p_norm) == len(p_tall) == len(p_wide) == 4
    assert all(b[0] == 0 and b[2] == 100 for b in p_tall)
    assert all(b[1] == 0 and b[3] == 100 for b in p_wide)


def test_box_prior_map_does_not_stretch_distant_tails():
    prior = _box_prior_map([320, 240, 640, 480], [[20, 20, 80, 80]], (640, 480), res=24, sigma=0.18)
    assert float(prior.max()) < 0.15


@pytest.mark.parametrize(
    "relation,expected_check",
    [
        ("left", lambda px, py, cx, cy: px < cx),
        ("right", lambda px, py, cx, cy: px > cx),
        ("above", lambda px, py, cx, cy: py < cy),
        ("below", lambda px, py, cx, cy: py > cy),
    ],
)
def test_global_landmark_relation_field_direction(relation, expected_check):
    field = _relational_field_from_landmarks([0, 0, 640, 480], (640, 480), [(0.5, 0.5)], relation, res=24, sharpness=2.5)
    py, px = np.unravel_index(int(np.argmax(field)), field.shape)
    assert expected_check(px, py, 12, 12)


def test_between_two_landmarks_peaks_at_midpoint():
    field = _relational_field_from_landmarks(
        [0, 0, 640, 480], (640, 480), [(0.2, 0.5), (0.8, 0.5)], "between", res=24, sharpness=2.5
    )
    py, px = np.unravel_index(int(np.argmax(field)), field.shape)
    assert 9 <= px <= 14 and 9 <= py <= 14


def test_p0_1_direction_field_never_overturns_stage1_with_flat_visual_scores():
    """Exact regression test for GPT P0-1: constant 0.19 scorer must NOT flip correct Stage 1."""
    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    gt = [130, 170, 190, 230]
    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, "vstar_gist_single", scorer=FlatConstantScorer())

    inp = SelectorInput(
        "s_flat", (640, 480), "the red cup on the left",
        [{"bbox": gt, "score": 0.9}], [], 128, {"has_relation": True, "image": im},
    )
    prop = sel.select(inp)[0]
    vwm = sel.last_vwm
    assert vwm is not None
    assert vwm.kept_stage1 is True
    assert vwm.jumped_from_stage1 is False
    assert vwm.matched_sem_margin == pytest.approx(0.0, abs=1e-6)
    assert _coverage(prop.bbox, gt) == 1.0


def test_p0_2_early_stop_uses_winning_window_own_zscore_not_borrowed():
    """Regression test for GPT P0-2: winning window with low own z must NOT borrow peak z from another window."""

    class SplitPeakScorer:
        """Rightmost window (idx 8) has huge target score (z~2.8), leftmost (idx 0) has low score
        but wins fused_score because of 'left' unary context bonus."""

        def metadata(self):
            return {"model_source": "split_peak_mock", "model_type": "siglip", "device": "cpu", "dtype": "float32", "num_parameters": 0}

        def score_views(self, views, texts):
            out = np.full((len(views), len(texts)), 0.22, dtype=np.float32)
            if len(views) >= 9:
                # Window 8 (bottom-right) has high semantic peak -> z > 2.5
                out[8, :] = 0.29
                # Window 0 (top-left) is only slightly above mean (own z < 0.8),
                # yet its 'left' context bonus (~0.24) pushes its fused score past window 8!
                out[0, :] = 0.235
            return out

    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, "vstar_pure_search", scorer=SplitPeakScorer())
    inp = SelectorInput(
        "s_own_z", (640, 480), "the cup on the left",
        [{"bbox": [0, 0, 640, 480]}], [], 128, {"has_relation": True, "image": im},
    )
    sel.select(inp)
    vwm = sel.last_vwm
    assert vwm is not None
    # Winning window is NOT window 8, so its own z-score must be well below early_stop_z (1.85)
    assert vwm.peak_z < 1.2
    assert vwm.early_stop_reason != "z_and_area"
    assert vwm.search_steps == vcfg["vstar"]["max_steps"]


def test_realistic_siglip_pure_vstar_zooms_deep_without_crop_inflation():
    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    gt = [515, 365, 575, 425]
    ImageDraw.Draw(im).rectangle(gt, fill=(240, 20, 20))

    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, "vstar_direct", scorer=RealisticSigLIPScorer())

    inp = SelectorInput(
        "s_corner", (640, 480), "the red block",
        [{"bbox": [0, 0, 640, 480]}], [], 192, {"has_relation": False, "image": im},
    )
    proposals = sel.select(inp)
    assert len(proposals) == 1
    assert _coverage(proposals[0].bbox, gt) >= 0.90
    assert area(proposals[0].bbox) / (640 * 480) <= vcfg["vstar"]["detail_max_area_ratio"] + 0.02
    vwm = sel.last_vwm
    assert vwm is not None
    assert vwm.siglip_views == 9 * vwm.search_steps
    assert vwm.search_steps >= 2
    assert area(vwm.target_box) < 0.12 * (640 * 480)
    assert len(vwm.step_traces) == vwm.search_steps

    # Also verify depth-fair queue descends to Level 3 when early stop is disabled
    vcfg_deep = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    vcfg_deep["vstar"]["early_stop_min_score"] = 1.0
    sel_deep = build_vstar_selector(cfg, vcfg_deep, "vstar_direct", scorer=RealisticSigLIPScorer())
    sel_deep.select(inp)
    assert sel_deep.last_vwm is not None
    assert sel_deep.last_vwm.search_steps == vcfg_deep["vstar"]["max_steps"]
    assert min(area(b) for b in sel_deep.last_vwm.search_path_boxes) < 0.15 * (640 * 480)


def test_realistic_siglip_relational_disambiguation_no_child_hallucination():
    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    draw = ImageDraw.Draw(im)
    left_red = [75, 205, 145, 275]
    blue_landmark = [285, 190, 355, 280]
    right_red = [495, 205, 565, 275]
    draw.rectangle(left_red, fill=(240, 20, 20))
    draw.rectangle(blue_landmark, fill=(20, 20, 240))
    draw.rectangle(right_red, fill=(240, 20, 20))

    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, "vstar_pure_search", scorer=RealisticSigLIPScorer())

    for expr, expected_gt in [
        ("the red cube to the left of the blue bottle", left_red),
        ("the red cube to the right of the blue bottle", right_red),
    ]:
        inp = SelectorInput(
            "s_rel", (640, 480), expr, [{"bbox": [0, 0, 640, 480]}], [], 128, {"has_relation": True, "image": im}
        )
        prop = sel.select(inp)[0]
        assert _coverage(prop.bbox, expected_gt) >= 0.85
        assert area(prop.bbox) / (640 * 480) <= vcfg["vstar"]["max_context_area_ratio"] + 0.02
        assert sel.last_vwm is not None and sel.last_vwm.landmark_z >= 1.0


def test_matched_scale_stage1_verification_gate_and_full_telemetry():
    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    gt = [480, 320, 560, 400]
    ImageDraw.Draw(im).rectangle(gt, fill=(240, 20, 20))

    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, "vstar_gist_single", scorer=RealisticSigLIPScorer())

    # Good Stage-1 box -> kept_stage1 == True, jumped_from_stage1 == False
    inp_good = SelectorInput(
        "s_good", (640, 480), "the red box", [{"bbox": [475, 315, 565, 405], "score": 0.9}],
        [], 128, {"has_relation": False, "image": im},
    )
    prop_good = sel.select(inp_good)[0]
    vwm_g = sel.last_vwm
    assert vwm_g is not None
    assert vwm_g.kept_stage1 is True and vwm_g.jumped_from_stage1 is False
    assert vwm_g.stage1_matched_sem is not None and vwm_g.search_matched_sem is not None
    assert vwm_g.best_search_box is not None and len(vwm_g.step_traces) >= 2
    assert _coverage(prop_good.bbox, gt) >= 0.95

    # Wrong Stage-1 box -> matched-scale visual evidence overrides & jumps to GT
    inp_wrong = SelectorInput(
        "s_wrong", (640, 480), "the red box", [{"bbox": [20, 20, 90, 90], "score": 0.9}],
        [], 128, {"has_relation": False, "image": im},
    )
    prop_wrong = sel.select(inp_wrong)[0]
    vwm_w = sel.last_vwm
    assert vwm_w is not None
    assert vwm_w.kept_stage1 is False and vwm_w.jumped_from_stage1 is True
    assert vwm_w.matched_sem_margin is not None and vwm_w.matched_sem_margin > 0.03
    assert _coverage(prop_wrong.bbox, gt) >= 0.85


@pytest.mark.parametrize("has_rel", [False, True])
def test_p1_1_vwm_dual_view_strictly_wider_and_area_capped(has_rel):
    from scripts.run_vstar_eval import _exact_union_area

    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    ImageDraw.Draw(im).rectangle([260, 190, 340, 270], fill=(240, 20, 20))
    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, "vstar_gist_vwm", scorer=RealisticSigLIPScorer())

    expr = "the red square next to the blue cup" if has_rel else "the red square"
    refs = [{"bbox": [280, 200, 320, 250]}] if has_rel else []
    inp = SelectorInput(
        "s_vwm", (640, 480), expr, [{"bbox": [260, 190, 340, 270], "score": 0.9}],
        refs, 128, {"has_relation": has_rel, "image": im},
    )
    props = sel.select(inp)
    assert len(props) == 2
    t, c = props[0].bbox, props[1].bbox
    assert t != c and area(c) > area(t)
    # Strict containment: context view MUST fully contain tight view (even on edge cases!)
    assert c[0] <= t[0] and c[1] <= t[1] and c[2] >= t[2] and c[3] >= t[3]
    assert area(c) / (640 * 480) <= vcfg["vstar"]["vwm_max_context_area_ratio"] + 1e-6
    assert sum(p.token_budget for p in props) == 128

    # Edge-case regression from GPT review: tall left-edge tight box + wide context box
    from src.selectors.vstar_search import _fit_enclosing_box

    t_edge = [0, 0, 74, 444]
    c_edge = _fit_enclosing_box(t_edge, [52, 36, 589, 409], (640, 480), 64, 0.65)
    assert c_edge[0] <= t_edge[0] and c_edge[1] <= t_edge[1] and c_edge[2] >= t_edge[2] and c_edge[3] >= t_edge[3]
    assert area(c_edge) / (640 * 480) <= 0.65 + 1e-6
    # Exact pixel union area (A1 + A2 - A_inter), NOT bounding-box hull area
    assert _exact_union_area([[0, 0, 100, 100], [50, 50, 150, 150]]) == 17500.0


def test_vstar_no_decomp_does_not_leak_has_relation():
    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    ImageDraw.Draw(im).rectangle([260, 190, 340, 270], fill=(240, 20, 20))
    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, "vstar_no_decomp", scorer=RealisticSigLIPScorer())

    inp_t = SelectorInput(
        "s1", (640, 480), "the red square", [{"bbox": [260, 190, 340, 270]}],
        [{"bbox": [100, 100, 160, 160]}], 128, {"has_relation": True, "image": im},
    )
    inp_f = SelectorInput(
        "s1", (640, 480), "the red square", [{"bbox": [260, 190, 340, 270]}],
        [{"bbox": [100, 100, 160, 160]}], 128, {"has_relation": False, "image": im},
    )
    assert sel.select(inp_t) == sel.select(inp_f)


@pytest.mark.parametrize(
    "variant",
    [
        "vstar_selective",
        "vstar_cascade",
        "vstar_vwm_fusion",
        "vstar_vwm_fusion_tight",
        "vstar_gist_single",
        "vstar_pure_search",
        "vstar_no_decomp",
        "vstar_gist_vwm",
        "vstar_direct",
    ],
)
def test_all_variants_budget_bounds_and_zero_gt_leakage(variant):
    im = Image.new("RGB", (640, 480), color=(120, 120, 120))
    ImageDraw.Draw(im).rectangle([200, 150, 280, 230], fill=(240, 20, 20))
    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    sel = build_vstar_selector(cfg, vcfg, variant, scorer=RealisticSigLIPScorer())

    inp_a = SelectorInput(
        "s1", (640, 480), "the red object next to the blue cup",
        [{"bbox": [180, 140, 290, 240], "score": 0.9}], [{"bbox": [350, 150, 420, 240]}],
        128, {"has_relation": True, "image": im, "gt_bbox": [0, 0, 10, 10], "slice": "both_hard"},
    )
    inp_b = SelectorInput(
        "s1", (640, 480), "the red object next to the blue cup",
        [{"bbox": [180, 140, 290, 240], "score": 0.9}], [{"bbox": [350, 150, 420, 240]}],
        128, {"has_relation": True, "image": im, "gt_bbox": [500, 350, 620, 460], "slice": "other"},
    )
    props_a, props_b = sel.select(inp_a), sel.select(inp_b)
    assert props_a == props_b
    assert sum(p.token_budget for p in props_a) <= inp_a.budget_local
    for p in props_a:
        x1, y1, x2, y2 = p.bbox
        assert all(isinstance(c, int) for c in p.bbox)
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480
        assert (x2 - x1) >= 64 and (y2 - y1) >= 64


def test_registry_and_runner_end_to_end_integration(tmp_path):
    img_path = tmp_path / "scene.jpg"
    im = Image.new("RGB", (640, 480), color=(128, 128, 128))
    ImageDraw.Draw(im).rectangle([200, 150, 320, 270], fill=(240, 20, 20))
    im.save(img_path)

    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    cfg["project"]["output_dir"] = str(tmp_path / "out")
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
    register_vstar_selectors(vcfg, scorer=RealisticSigLIPScorer())
    selector = RuleSelector("vstar_gist_single", cfg)
    assert isinstance(selector, VStarLiteSelector)

    class FakeModel:
        def call(self, images, budgets, prompt_text, local_flags):
            raw = (
                '{"candidates":[{"bbox_2d":[300,300,500,500],"score":0.9}],"reference_objects":[]}'
                if local_flags == [False]
                else '{"bbox_2d":[200,200,800,800]}'
            )
            return dict(
                raw_text=raw,
                visual_tokens_per_image=budgets,
                total_visual_tokens=sum(budgets),
                resized_sizes=[img.size for img in images],
                original_sizes=[img.size for img in images],
                image_grid_thw=[[1, 2, 2]] * len(images),
                latency_ms=1.0,
            )

    sample = {
        "sample_id": "vstar_e2e_1", "split": "test", "image_path": str(img_path),
        "width": 640, "height": 480, "expression": "the red square",
        "gt_bbox": [200, 150, 320, 270], "meta": {"has_relation": False, "slice": "detail_heavy"},
    }
    res = Runner(cfg, FakeModel()).run(
        [sample], "vstar_test", "vstar_gist_single", 192, mode="local_only", selector=selector
    )
    assert res["n"] == 1
    assert res["avg_visual_tokens_total"] <= 192


def test_staged_writer_manifest_validation_and_rescue_vs_harm_analysis(tmp_path):
    from scripts.analyze_vstar import analyze_folder
    from scripts.run_vstar_eval import _StagedWriter, _primary_coverage

    assert _primary_coverage(
        [{"bbox": [0, 0, 50, 50]}, {"bbox": [100, 100, 200, 200]}], [100, 100, 200, 200]
    ) == 0.0

    # StagedWriter treats Drive as canonical on init
    drive_f = tmp_path / "drive" / "m.jsonl"
    stage_f = tmp_path / "stage" / "m.jsonl"
    w = _StagedWriter(drive_f, stage_f)
    w.append_row({"sample_id": "a", "val": 1})
    w.sync_to_drive()
    assert drive_f.exists() and list(_StagedWriter(drive_f, tmp_path / "stage2" / "m.jsonl").load_saved()) == ["a"]
    drive_f.unlink()
    assert list(_StagedWriter(drive_f, stage_f).load_saved()) == []

    # P1-3: Uniform partial run (all methods stopped at 1/2) MUST be caught against manifest!
    manifest = tmp_path / "test_val.json"
    manifest.write_text(json.dumps([
        {"sample_id": "1", "image_path": str(tmp_path / "missing1.jpg")},
        {"sample_id": "2", "image_path": str(tmp_path / "missing2.jpg")},
    ]))
    dest = tmp_path / "vstar" / "val_b192"
    dest.mkdir(parents=True)
    (dest / "spec.json").write_text(json.dumps({"split": "val", "budget": 192, "coverage_only": False}))

    def make_row(sid, method, iou_val, cov, area_r, s1_iou):
        return {
            "sample_id": sid, "method": method, "budget": 192, "slice": "both_hard" if sid == "1" else "detail_heavy",
            "has_relation": sid == "1", "image_hash": f"hash_{sid}", "seen_train": False, "seen_val": True,
            "gt_bbox": [100, 100, 200, 200], "stage1_top1_box": [10, 10, 50, 50], "stage1_top1_iou": s1_iou,
            "crops": [{"bbox": [90, 90, 210, 210], "token_budget": 128, "tag": method}],
            "crop_area_ratio": area_r, "context_crop_area_ratio": 0.55 if method == "vstar_gist_vwm" else None,
            "union_crop_area_ratio": 0.55 if method == "vstar_gist_vwm" else area_r,
            "crop_target_coverage": cov, "any_crop_coverage": cov,
            "prediction": [100, 100, 200, 200] if iou_val > 0.5 else [10, 10, 50, 50],
            "iou": iou_val, "parse_failed": False,
            "visual_tokens_stage1": 0 if method == "vstar_direct" else 64,
            "visual_tokens_stage2": 192 if method == "vstar_direct" else 128,
            "visual_tokens_total": 192, "latency_ms": 100.0, "latency_mode": "batched_amortized",
            "search_ms": 20.0 if method.startswith("vstar_") else 0.0, "siglip_views": 29,
            "kept_stage1": False, "jumped_from_stage1": True,
        }

    # Both methods only have sample "1" (missing "2") -> strict mode MUST raise!
    (dest / "fixed_1.8.jsonl").write_text(json.dumps(make_row("1", "fixed_1.8", 0.0, 0.1, 0.25, 0.0)) + "\n")
    (dest / "vstar_direct.jsonl").write_text(json.dumps(make_row("1", "vstar_direct", 0.85, 0.98, 0.30, 0.0)) + "\n")
    with pytest.raises(ValueError, match="incomplete split"):
        analyze_folder(dest, manifest_path=manifest, strict=True)

    # Complete both methods -> passes strict mode cleanly
    (dest / "fixed_1.8.jsonl").write_text(
        "\n".join([
            json.dumps(make_row("1", "fixed_1.8", 0.0, 0.1, 0.25, 0.0)),
            json.dumps(make_row("2", "fixed_1.8", 0.8, 1.0, 0.25, 0.7)),
        ]) + "\n"
    )
    (dest / "vstar_direct.jsonl").write_text(
        "\n".join([
            json.dumps(make_row("1", "vstar_direct", 0.85, 0.98, 0.30, 0.0)),
            json.dumps(make_row("2", "vstar_direct", 0.9, 1.0, 0.30, 0.7)),
        ]) + "\n"
    )
    rep = analyze_folder(dest, manifest_path=manifest, strict=True)
    assert rep["n_common"] == 2 and rep["n_expected"] == 2 and not rep["warnings"]
    assert rep["groups"]["stage1_zero_iou"]["paired"]["vstar_direct"]["fixed_1.8"]["wins"] == 1
    assert (dest / "figures" / "vstar_methods_b192.png").exists()


def test_search_confidence_last_margin_and_selective_routing():
    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())

    # 1. High-confidence scene -> local crop with full budget, not escalated
    im_clear = Image.new("RGB", (640, 480), color=(120, 120, 120))
    ImageDraw.Draw(im_clear).rectangle([420, 260, 500, 340], fill=(245, 15, 15))
    sel_hi = build_vstar_selector(cfg, vcfg, "vstar_selective", scorer=RealisticSigLIPScorer())
    inp_hi = SelectorInput(
        "sel_hi", (640, 480), "the red cube", [{"bbox": [0, 0, 640, 480]}], [], 192,
        {"has_relation": False, "image": im_clear},
    )
    props_hi = sel_hi.select(inp_hi)
    vwm_hi = sel_hi.last_vwm
    assert vwm_hi is not None
    last_wins = [w for w in vwm_hi.step_traces[-1]["windows"] if not w["is_stage1_probe"]]
    sems = sorted([w["sem_score"] for w in last_wins], reverse=True)
    assert vwm_hi.last_margin == pytest.approx(sems[0] - sems[1], abs=1e-3)
    assert vwm_hi.search_confidence == pytest.approx(vwm_hi.semantic_score + vwm_hi.last_margin, abs=1e-6)
    assert vwm_hi.search_confidence >= 0.24
    assert vwm_hi.escalated is False
    assert len(props_hi) == 1 and props_hi[0].token_budget == 192 and props_hi[0].tag == "vstar_selective_local"
    assert props_hi[0].bbox != [0, 0, 640, 480]

    # 2. Ambiguous / flat scene (sem=0.19, margin=0.0 -> conf=0.19 < 0.24) -> full image fallback
    sel_lo = build_vstar_selector(cfg, vcfg, "vstar_selective", scorer=FlatConstantScorer())
    inp_lo = SelectorInput(
        "sel_lo", (640, 480), "the red cube", [{"bbox": [0, 0, 640, 480]}], [], 192,
        {"has_relation": False, "image": im_clear},
    )
    props_lo = sel_lo.select(inp_lo)
    vwm_lo = sel_lo.last_vwm
    assert vwm_lo is not None
    assert vwm_lo.last_margin == pytest.approx(0.0, abs=1e-6)
    assert vwm_lo.search_confidence == pytest.approx(0.19, abs=1e-6)
    assert vwm_lo.escalated is True
    assert len(props_lo) == 1 and props_lo[0].bbox == [0, 0, 640, 480]
    assert props_lo[0].token_budget == 192 and props_lo[0].tag == "vstar_selective_global"


def test_cascade_on_demand_stage1_and_budget_accounting(tmp_path):
    from scripts.run_vstar_eval import _run_cascade

    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())

    # High-conf image (bright red target) vs low-conf image (flat gray -> no visual peak)
    im_hi_path = tmp_path / "hi.jpg"
    im_hi = Image.new("RGB", (640, 480), color=(120, 120, 120))
    ImageDraw.Draw(im_hi).rectangle([420, 260, 500, 340], fill=(245, 15, 15))
    im_hi.save(im_hi_path)

    im_lo_path = tmp_path / "lo.jpg"
    im_lo = Image.new("RGB", (640, 480), color=(128, 128, 128))
    im_lo.save(im_lo_path)

    rows = [
        {
            "sample_id": "hi_1", "split": "test", "image_path": str(im_hi_path), "width": 640, "height": 480,
            "expression": "the red square", "gt_bbox": [420, 260, 500, 340],
            "meta": {"slice": "detail_heavy", "has_relation": False},
        },
        {
            "sample_id": "lo_1", "split": "test", "image_path": str(im_lo_path), "width": 640, "height": 480,
            "expression": "the red square", "gt_bbox": [100, 100, 180, 180],
            "meta": {"slice": "context_heavy", "has_relation": False},
        },
    ]

    class FakeBatchModel:
        def __init__(self):
            self.stage1_calls = 0
            self.single_full_calls = 0
            self.stage2_calls = []

        def call_batch(self, jobs):
            outs = []
            for img, bud, ptxt, is_local in jobs:
                if '"candidates"' in ptxt:
                    self.stage1_calls += 1
                    outs.append({
                        "raw_text": '{"candidates":[{"bbox_2d":[150,200,300,400],"score":0.9}],"reference_objects":[]}',
                        "total_visual_tokens": bud,
                        "visual_tokens_per_image": [bud],
                        "resized_sizes": [img.size],
                        "latency_ms": 25.0,
                    })
                else:
                    if not is_local:
                        self.single_full_calls += 1
                    self.stage2_calls.append(bud)
                    outs.append({
                        "raw_text": '{"bbox_2d":[200,200,800,800]}',
                        "total_visual_tokens": bud,
                        "visual_tokens_per_image": [bud],
                        "resized_sizes": [img.size],
                        "latency_ms": 15.0,
                    })
            return outs

    for budget in (192, 128):
        sel = build_vstar_selector(cfg, vcfg, "vstar_cascade", scorer=RealisticSigLIPScorer())
        model = FakeBatchModel()
        dest = tmp_path / f"cascade_b{budget}"
        dest.mkdir(parents=True)
        cache_path = tmp_path / f"cache_b{budget}" / "stage1.jsonl"
        _run_cascade(
            method="vstar_cascade",
            selector=sel,
            method_spec={"method": "vstar_cascade", "budget": budget, "stage1_tag": "t1"},
            rows=rows,
            stages_preloaded=None,
            stage1_cache_path=cache_path,
            staging_s1=None,
            manifest_hash="mhash",
            hash_cache={"hi_1": "h1", "lo_1": "h2"},
            seen={"train": set(), "val": set()},
            cfg=cfg,
            model=model,
            dest=dest,
            staging_dest=None,
            budget=budget,
            batch_size=8,
            coverage_only=False,
        )
        recs = {r["sample_id"]: r for r in map(json.loads, (dest / "vstar_cascade.jsonl").read_text().splitlines())}
        # Stage 1 MUST only be called for the low-confidence sample (1 call, NOT 2!)
        assert model.stage1_calls == 1
        assert recs["hi_1"]["escalated"] is False
        assert recs["hi_1"]["visual_tokens_stage1"] == 0
        assert recs["hi_1"]["visual_tokens_stage2"] == budget
        assert recs["hi_1"]["visual_tokens_total"] <= budget
        assert recs["hi_1"]["latency_ms"] == pytest.approx(15.0)
        assert recs["hi_1"]["search_confidence"] >= 0.24

        assert recs["lo_1"]["escalated"] is True
        assert recs["lo_1"]["visual_tokens_stage1"] == 64
        assert recs["lo_1"]["visual_tokens_stage2"] == budget - 64
        assert recs["lo_1"]["visual_tokens_total"] == budget
        assert recs["lo_1"]["latency_ms"] == pytest.approx(40.0)
        assert recs["lo_1"]["search_confidence"] < 0.24
        assert recs["lo_1"]["union_crop_area_ratio"] < 0.75

    # Also verify analyze_folder handles vstar_selective & vstar_cascade + latency pareto chart
    from scripts.analyze_vstar import analyze_folder
    from scripts.run_vstar_eval import _run_two_stage_single_view

    dest_192 = tmp_path / "cascade_b192"
    (dest_192 / "spec.json").write_text(json.dumps({"split": "val", "budget": 192, "coverage_only": False}))
    sel_s = build_vstar_selector(cfg, vcfg, "vstar_selective", scorer=RealisticSigLIPScorer())
    model_s = FakeBatchModel()
    _run_two_stage_single_view(
        method="vstar_selective",
        selector=sel_s,
        method_spec={"method": "vstar_selective", "budget": 192, "stage1_tag": ""},
        rows=rows,
        stages=None,
        hash_cache={"hi_1": "h1", "lo_1": "h2"},
        seen={"train": set(), "val": set()},
        cfg=cfg,
        model=model_s,
        dest=dest_192,
        staging_dest=None,
        budget=192,
        batch_size=8,
        zero_stage1=True,
        coverage_only=False,
    )
    # Selective full-image branch sends is_local=False (matching single_same), local branch sends is_local=True
    assert model_s.stage1_calls == 0 and model_s.single_full_calls == 1 and model_s.stage2_calls == [192, 192]
    sel_recs = {r["sample_id"]: r for r in map(json.loads, (dest_192 / "vstar_selective.jsonl").read_text().splitlines())}
    assert sel_recs["hi_1"]["escalated"] is False and sel_recs["hi_1"]["visual_tokens_stage1"] == 0
    assert sel_recs["lo_1"]["escalated"] is True and sel_recs["lo_1"]["crops"][0]["bbox"] == [0, 0, 640, 480]
    assert sel_recs["lo_1"]["visual_tokens_stage1"] == 0 and sel_recs["lo_1"]["visual_tokens_total"] == 192
    assert json.loads((dest_192 / "vstar_selective.spec.json").read_text())["stage1_tag"] == ""
    assert json.loads((dest_192 / "vstar_cascade.spec.json").read_text())["stage1_tag"] == "t1"

    rep = analyze_folder(dest_192)
    assert rep["groups"]["all"]["scores"]["vstar_selective"]["escalate_rate"] == pytest.approx(0.5)
    assert rep["groups"]["all"]["scores"]["vstar_cascade"]["escalate_rate"] == pytest.approx(0.5)
    assert (dest_192 / "figures" / "vstar_latency_b192.png").exists()

    # Stage-1 cache generated at batch_size=64 can be reused read-only at batch_size=32,
    # while attempting to append missing rows at a different batch_size still raises with diff details.
    from scripts.run_vstar_eval import _load_or_run_stage1

    cache_bs = tmp_path / "cache_bs" / "stage1.jsonl"
    m_bs = FakeBatchModel()
    _load_or_run_stage1([rows[0]], cfg, "mhash_bs", m_bs, cache_bs, None, batch_size=64, coverage_only=False)
    reused = _load_or_run_stage1([rows[0]], cfg, "mhash_bs", None, cache_bs, None, batch_size=32, coverage_only=False)
    assert "hi_1" in reused and m_bs.stage1_calls == 1
    with pytest.raises(ValueError, match="batch_size: existing=64 vs current=32"):
        _load_or_run_stage1(rows, cfg, "mhash_bs", m_bs, cache_bs, None, batch_size=32, coverage_only=False)
