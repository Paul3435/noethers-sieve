import json
from xml.etree import ElementTree

import pytest

from noethers_sieve.cli import main


def test_demo_writes_machine_readable_coefficients_and_svg(tmp_path):
    output = tmp_path / "model.json"
    figure = tmp_path / "figure.svg"
    main(["demo", "duffing", "--json", str(output), "--svg", str(figure)])
    report = json.loads(output.read_text())
    assert report["test_paths"] == 12
    assert report["candidates"][0]["test_drift"] < 0.01
    assert ElementTree.parse(figure).getroot().tag.endswith("svg")


def test_csv_with_disjoint_groups_and_unequal_lengths(tmp_path):
    header = "trajectory,a,b\n"
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text(header + "a,1,1\na,2,0\nb,3,1\nb,2,2\nb,1,3\n")
    test.write_text(header + "c,0,3\nc,1,2\nd,2,4\nd,4,2\n")
    model = tmp_path / "model.json"
    main(["fit", str(train), str(test), "--json", str(model)])
    (law,) = json.loads(model.read_text())["candidates"]
    assert law["coefficients"] == pytest.approx({"a": 1, "b": 1})
    assert law["test_drift"] < 1e-10


def test_shared_id_is_rejected(tmp_path, capsys):
    data = tmp_path / "train.csv"
    data.write_text("trajectory,a,b\nshared,1,1\nshared,2,0\n")
    with pytest.raises(SystemExit):
        main(["fit", str(data), str(data)])
    assert "disjoint" in capsys.readouterr().err
