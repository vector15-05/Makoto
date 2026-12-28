"""Turn an arXiv ID, a PDF or a text file into plain text."""

import io
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from makoto.errors import MakotoError

MAX_FILE_BYTES = 50 * 1024**2
MAX_CHARACTERS = 200_000
_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?")


class PaperError(MakotoError):
    pass


@dataclass(frozen=True)
class Paper:
    source: str
    text: str
    was_cut: bool = False


def load_paper(source: str) -> Paper:
    path = Path(source).expanduser()
    if path.is_file():
        with path.open("rb") as file:
            content = file.read(MAX_FILE_BYTES + 1)
        name = path.name
    elif arxiv_id := find_arxiv_id(source):
        content = _download(f"https://arxiv.org/pdf/{arxiv_id}")
        name = f"arXiv:{arxiv_id}"
    else:
        raise PaperError(f"{source!r} is neither a file nor an arXiv ID such as 1607.01759.")
    if len(content) > MAX_FILE_BYTES:
        raise PaperError("The paper is larger than 50 MB.")

    text = _pdf_text(content) if content.startswith(b"%PDF") else _plain_text(content)
    if len(text.split()) < 50:
        raise PaperError("Almost no text was found in the paper. It may be a scan.")
    return Paper(name, text[:MAX_CHARACTERS], was_cut=len(text) > MAX_CHARACTERS)


def find_arxiv_id(source: str) -> str | None:
    """The ID in `1607.01759`, `arXiv:1607.01759v2` or an arxiv.org link."""
    text = re.sub(r"^(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/", "", source.strip())
    text = re.sub(r"^arxiv:", "", text, flags=re.IGNORECASE).removesuffix(".pdf")
    return text if _ARXIV_ID.fullmatch(text) else None


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "makoto"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read(MAX_FILE_BYTES + 1)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise PaperError(f"arXiv has no such paper: {url}") from None
        raise PaperError(f"arXiv answered with error {error.code}. Try again later.") from None
    except OSError as error:
        raise PaperError(f"The paper could not be downloaded: {error}") from error


def _pdf_text(content: bytes) -> str:
    try:
        pages = [page.extract_text() for page in PdfReader(io.BytesIO(content)).pages]
    except Exception as error:  # pypdf raises many types on damaged files
        raise PaperError(f"The PDF could not be read: {type(error).__name__}") from error
    # Badly encoded fonts can produce characters that can't be saved.
    return "\n\n".join(pages).encode("utf-8", "replace").decode()


def _plain_text(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        raise PaperError("The file is neither a PDF nor UTF-8 text.") from None
