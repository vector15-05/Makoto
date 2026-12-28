import io
import urllib.error

import pytest
from pypdf import PdfWriter

from makoto import paper
from makoto.paper import PaperError, find_arxiv_id, load_paper

WORDS = "word " * 100


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("1607.01759", "1607.01759"),
        ("arXiv:1607.01759v3", "1607.01759v3"),
        ("https://arxiv.org/abs/1607.01759", "1607.01759"),
        ("https://arxiv.org/pdf/1607.01759v3.pdf", "1607.01759v3"),
        ("hep-th/9901001", "hep-th/9901001"),
        ("math.GT/0309136", "math.GT/0309136"),
        ("../../etc/passwd", None),
        ("https://example.com/1607.01759", None),
        ("1607.01759?x=1", None),
        ("paper", None),
    ],
)
def test_arxiv_ids(source, expected):
    assert find_arxiv_id(source) == expected


def test_text_file(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text(WORDS)
    loaded = load_paper(str(path))
    assert (loaded.source, loaded.text, loaded.was_cut) == ("paper.txt", WORDS, False)


def test_long_papers_are_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "MAX_CHARACTERS", 300)
    path = tmp_path / "paper.txt"
    path.write_text(WORDS)
    loaded = load_paper(str(path))
    assert len(loaded.text) == 300 and loaded.was_cut


def test_download(monkeypatch):
    asked = []

    def answer(request, timeout):
        asked.append((request.full_url, request.get_header("User-agent")))
        return io.BytesIO(WORDS.encode())

    monkeypatch.setattr(paper.urllib.request, "urlopen", answer)
    assert load_paper("arXiv:1607.01759").source == "arXiv:1607.01759"
    assert asked == [("https://arxiv.org/pdf/1607.01759", "makoto")]


def test_unknown_paper(monkeypatch):
    def answer(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "", {}, None)

    monkeypatch.setattr(paper.urllib.request, "urlopen", answer)
    with pytest.raises(PaperError, match="no such paper"):
        load_paper("9999.99999")


def test_unusable_files(tmp_path):
    scan = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(scan)
    for content, message in [
        (scan.getvalue(), "scan"),
        (b"%PDF-1.7 broken", "could not be read"),
        (b"\xff\xfe\x00", "neither a PDF nor"),
        (b"too short", "Almost no text"),
    ]:
        path = tmp_path / "paper"
        path.write_bytes(content)
        with pytest.raises(PaperError, match=message):
            load_paper(str(path))
    with pytest.raises(PaperError, match="neither a file nor an arXiv ID"):
        load_paper("missing.pdf")
