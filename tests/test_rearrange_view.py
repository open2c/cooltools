from unittest.mock import patch

from cooltools.cli.rearrange import rearrange


def test_rearrange_bed3(tmp_path):
    path = tmp_path / "view.bed"
    for header in ("", "chrom\tstart\tend\n"):
        path.write_text(header + "chr1\t0\t10\nchr1\t10\t20\n")
        with patch("cooler.Cooler"), patch(
            "cooltools.api.rearrange.rearrange_cooler"
        ) as run:
            rearrange.callback(
                "in.cool", "out.cool", str(path), None, None, None, 100, "w"
            )
        view = run.call_args[0][1]
        assert list(view["name"]) == ["chr1:0-10", "chr1:10-20"]
        assert list(view["new_chrom"]) == ["chr1", "chr1"]
        assert list(view["strand"]) == ["+", "+"]
