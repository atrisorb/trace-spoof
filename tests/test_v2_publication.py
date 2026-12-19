"""Publication checks that run from a checkout without the research store."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from tracespoof.research.p20_figures import DETECTOR_ORDER, _profile, plt
from tracespoof.research.p20_reports import _count_pdf_pages
from tracespoof.research.p20_tables import cohort_counts
from tracespoof.research.paths import ResearchPaths

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "v2"


def test_published_inventory_matches_reports():
    table = REPORTS / "tables" / "tab01_corpus_overview"
    df = pd.read_csv(table.with_suffix(".csv"))
    pd.testing.assert_frame_equal(
        df, pd.read_parquet(table.with_suffix(".parquet")), check_dtype=False
    )
    assert df["Cohort"].tolist() == ["D0", "D1", "D2", "D3", "D4"]
    assert df["Speakers"].tolist() == [20, 12, 48, 48, 14]
    assert df["Masters"].tolist() == [3500, 600, 2394, 640, 994]
    assert (df["Trials"] == df["Masters"] * [7, 7, 7, 7, 5]).all()
    assert (df["Scores"] == df["Trials"] * len(DETECTOR_ORDER)).all()
    total = f"{df['Scores'].sum():,}"
    assert total in (REPORTS / "trace_spoof_v2_report_en.tex").read_text("utf-8")
    assert total.replace(",", ".") in (REPORTS / "trace_spoof_v2_sintesi_it.tex").read_text("utf-8")
    assert total in (ROOT / "docs" / "DATASET_CARD.md").read_text("utf-8")


def test_inventory_rejects_duplicate_score_in_place_of_missing_detector(tmp_path):
    paths = ResearchPaths.from_root(tmp_path)
    paths.ensure_dirs()
    keys = (
        "speakers",
        "bonafide_masters",
        "cloned_masters",
        "designed_masters",
        "eval_trials",
        "scores",
    )
    audit = {"metrics": {"counts": dict.fromkeys(keys, 1)}}
    (paths.v2_reports / "g8_p8.json").write_text(json.dumps(audit))
    folder = paths.pipeline_dir("P15")
    trial = {
        "trial_id": "a",
        "cohort_id": "D1",
        "master_id": "m",
        "local_speaker_id": "s",
        "label": "bonafide",
    }
    pd.DataFrame([trial]).to_parquet(folder / "v2_trials.parquet")
    detectors = list(DETECTOR_ORDER)
    detectors[-1] = detectors[0]
    pd.DataFrame({"trial_id": "a", "detector_id": detectors}).to_parquet(
        folder / "v2_scores.parquet"
    )
    with pytest.raises(ValueError, match="duplicated detector scores"):
        cohort_counts(paths)


def test_publication_assets_and_references():
    reports = json.loads((REPORTS / "reports_manifest.json").read_text("utf-8"))
    assert set(reports) == {"report_en", "sintesi_it", "supplement"}
    for report in reports.values():
        assert report["compiled"] and report["pages"] > 0
        assert report["overfull_boxes"] == 0
        assert (ROOT / report["pdf"]).is_file()
        if shutil.which("pdfinfo"):
            assert _count_pdf_pages(ROOT / report["pdf"]) == report["pages"]
    for kind, count, formats in (
        ("figures", 18, ("pdf", "png")),
        ("tables", 22, ("tex", "csv", "parquet")),
    ):
        manifest = json.loads((REPORTS / kind / f"{kind}_manifest.json").read_text("utf-8"))
        assert len(manifest[kind]) == manifest[f"n_{kind}"] == count
        for item in manifest[kind]:
            for fmt in formats:
                path = Path(item[fmt])
                assert path.parent == Path("reports/v2") / kind
                assert (ROOT / path).stat().st_size > 0
            if kind == "figures":
                with Image.open(ROOT / item["png"]) as image:
                    assert image.info["dpi"][0] == pytest.approx(220, abs=0.1)
                    image.verify()
                for key in ("report_en", "supplement"):
                    tex = (ROOT / reports[key]["tex"]).read_text("utf-8")
                    assert tex.count(f"figures/{item['fig_id']}.pdf") == 1


def test_channel_legend_clears_axis_and_tick_labels():
    fig = _profile(
        ["C0\nClean", "C4b\nWild05"], {key: [0, 1] for key in DETECTOR_ORDER}, "D2", "EER"
    )
    try:
        fig.canvas.draw()
        ax = fig.axes[0]
        legend = ax.get_legend().get_window_extent()
        assert legend.y1 < min(t.get_window_extent().y0 for t in ax.get_xticklabels())
    finally:
        plt.close(fig)
