import numpy as np

from laws.correction import (
    correct_views,
    correct_views_consensus,
    pairwise_inconsistency,
)
from laws.io import read_view_group
from laws.metrics.cross_view import correspondence_metrics
from laws.scene import SceneAnchors

from .conftest import CAMERAS, HEIGHT, WIDTH


def _frame(scene, t=0):
    clear = read_view_group(scene / "images", f"{t:03d}", CAMERAS)
    edited = read_view_group(scene / "edits" / "rain", f"{t:03d}", CAMERAS)
    anchors = SceneAnchors(scene, CAMERAS, WIDTH, HEIGHT, seed=1)(t)
    return clear, edited, anchors


def test_anchor_split_is_disjoint(scene):
    _, _, frame = _frame(scene)
    assert frame.correction.sum() > 100
    assert frame.evaluation.sum() > 100
    assert not (frame.correction & frame.evaluation).any()
    assert np.array_equal(frame.correction | frame.evaluation, frame.shared)


def test_luminance_correction_reduces_heldout_inconsistency(scene):
    clear, edited, frame = _frame(scene)
    corrected, info = correct_views(clear, edited, frame.projections, frame.correction)
    assert info["status"] == "applied"
    before = pairwise_inconsistency(clear, edited, frame.projections, frame.evaluation)
    after = pairwise_inconsistency(clear, corrected, frame.projections, frame.evaluation)
    assert after["error"] < 0.5 * before["error"]


def test_luminance_correction_respects_trigger(scene):
    clear, edited, frame = _frame(scene)
    corrected, info = correct_views(clear, edited, frame.projections, frame.correction, trigger=1e9)
    assert info["status"] == "unchanged"
    assert all(np.array_equal(corrected[c], edited[c]) for c in CAMERAS)


def test_consensus_correction_reduces_cec(scene):
    clear, edited, frame = _frame(scene)
    before = correspondence_metrics(clear, edited, frame.projections, frame.evaluation)
    for global_align in (False, True):
        corrected = correct_views_consensus(
            clear, edited, frame.projections, frame.correction, global_align=global_align
        )
        after = correspondence_metrics(clear, corrected, frame.projections, frame.evaluation)
        assert after["3D-CEC"] < before["3D-CEC"]
