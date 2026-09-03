from pathlib import Path


def test_reader_package_has_no_legacy_material():
    root = Path(__file__).resolve().parents[1]
    forbidden = (
        "dopa" + "mine", "dan" + "di", "gst_" + "drift", "galloni_" + "vo2",
        "claims" + ".py", "build_" + "release.py", "sha256" + "sums",
    )
    for path in root.rglob("*"):
        if (not path.is_file() or ".venv" in path.parts or "__pycache__" in path.parts
                or path.suffix in {".npz", ".pdf", ".png"}):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        assert not any(term in text or term in path.name.lower() for term in forbidden)
