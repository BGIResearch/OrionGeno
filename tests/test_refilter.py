from pathlib import Path

import pytest

from oriongeno import cli, prediction_runner
from oriongeno.gene_filter.refilter import filter_existing_outputs, filtered_path, reuse_prediction


def annotation():
    lines = ["##gff-version 3", "chr\tOrionGeno\tgene\t1\t90\t.\t+\t.\tID=g"]
    for tid, start, score in [("a", 1, "0.5000"), ("b", 50, "0.8000")]:
        for kind, attrs in [
            ("mRNA", f"ID={tid};Parent=g;learned_score={score};learned_threshold=0.5000"),
            ("CDS", f"Parent={tid}"),
        ]:
            lines.append(f"chr\tOrionGeno\t{kind}\t{start}\t{start + 20}\t.\t+\t.\t{attrs}")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("entry", ["predict", "multi"])
def test_existing_input_reused_without_genome_or_gpu(tmp_path, monkeypatch, entry):
    raw = tmp_path / "genes.gff3"
    original = annotation().replace("\tOrionGeno\t", "\tEvidence\t")
    raw.write_text(original)
    Path(str(raw) + ".filter_scores.tsv").write_text(
        "gene_id\tchrom\tstrand\tscore\tkeep\ttranscript_id\n"
        "g\tchr\t+\t0.49999\t1\ta\ng\tchr\t+\t0.80001\t1\tb\n"
    )
    monkeypatch.setattr(
        prediction_runner, "_run_prediction", lambda *a, **k: pytest.fail("Started inference")
    )
    monkeypatch.setattr(
        "oriongeno.multi_predict.validate_multi_args", lambda *a: pytest.fail("Started GPU setup")
    )
    for threshold, expected in [("0.5", 1), ("0.49999", 2), ("0.99", 0)]:
        cli.main(
            [
                entry,
                "--gene-filter-mode",
                "learned",
                "--output",
                str(raw),
                "--gene-filter-threshold",
                threshold,
            ]
        )
        text = filtered_path(raw).read_text()
        assert text.count("learned_score=") == expected
        assert all(
            line.split("\t")[1] == "OrionGeno"
            for line in text.splitlines()
            if not line.startswith("#")
        )
        assert raw.read_text() == original
        if expected:
            assert "learned_threshold=" + format(float(threshold), ".4f") in text


def test_validate_both_tracks_before_replacing_any_filtered_result(tmp_path):
    a, b = tmp_path / "genes.gff3", tmp_path / "genes.anno2.gff3"
    a.write_text(annotation())
    b.write_text(annotation().replace("learned_score=0.5000;", ""))
    filtered_path(a).write_text("previous result")
    with pytest.raises(ValueError, match="No transcript-level"):
        filter_existing_outputs([a, b], 0.3)
    assert filtered_path(a).read_text() == "previous result"
    assert not filtered_path(b).exists()


def test_previous_transcript_score_format(tmp_path):
    a = tmp_path / "old.gff3"
    text = annotation().replace("learned_score=0.5000;", "").replace("learned_score=0.8000;", "")
    a.write_text(
        "\n".join(
            line.replace("\t.\t+", "\t0.7\t+") if "\tmRNA\t" in line else line
            for line in text.splitlines()
        )
        + "\n"
    )
    filter_existing_outputs([a], 0.7)
    assert filtered_path(a).read_text().count("learned_score=0.7000") == 2


def test_only_missing_track_runs_inference(tmp_path):
    a = tmp_path / "raw.gff3"
    a.write_text(annotation())
    args = prediction_runner.build_predict_parser().parse_args(
        ["--output", str(a), "--gene-filter-mode", "learned", "--gene-tracks", "anno1,anno2"]
    )
    missing = []
    assert reuse_prediction(args, missing.append, "out")
    assert [x.gene_tracks for x in missing] == ["anno2"]
    assert Path(missing[0].out) == tmp_path / "raw.anno2.gff3"
    assert filtered_path(a).is_file()


def test_strict_is_no_longer_a_mode(monkeypatch):
    monkeypatch.setenv("ORIONGENO_GENE_FILTER_MODE", "strict")
    with pytest.raises(SystemExit):
        prediction_runner.build_predict_parser().parse_args([])

    with pytest.raises(SystemExit):
        prediction_runner.build_predict_parser().parse_args(["--gene-filter-mode", "strict"])
