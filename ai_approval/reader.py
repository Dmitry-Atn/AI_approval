import logging
import re
import warnings
from pathlib import Path

from pypdf import PdfReader

from .models import Issue, OperationalError, Packet, Page, Source
from .parser import parse_form

TITLE = re.compile(r"^\s*MEDICARE\s+PRIOR\s+AUTHORIZATION\s+REQUEST\s*$", re.I | re.M)
logger = logging.getLogger(__name__)


def read_source(path: Path, index: int) -> Source:
    logger.debug("pdf.read_started source_id=source_%d", index)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with path.open("rb") as stream:
                reader = PdfReader(stream, strict=True)
                if reader.is_encrypted or not reader.pages:
                    raise ValueError("Unsupported PDF")
                pages = []
                title_parts = []
                for number, page in enumerate(reader.pages, 1):
                    height = float(page.mediabox.height)

                    def title_visitor(text, cm, tm, font, size, number=number, height=height):
                        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
                        if number == 1 and height * 0.75 <= y <= height:
                            title_parts.append(text)

                    text = page.extract_text(visitor_text=title_visitor) or ""
                    pages.append(Page(number=number, text=text))
                    logger.debug(
                        "pdf.page_read source_id=source_%d page=%d characters=%d readable=%s",
                        index,
                        number,
                        len(text),
                        bool(text.strip()),
                    )
    except Exception:
        logger.debug("pdf.read_failed source_id=source_%d category=input_error", index)
        raise OperationalError("input_error", "Could not read an input PDF.") from None
    source = Source(
        source_id=f"source_{index}",
        filename=path.name,
        pages=pages,
        titled_form=bool(TITLE.match("".join(title_parts))),
    )
    logger.debug(
        "pdf.read_completed source_id=%s pages=%d titled_form=%s",
        source.source_id,
        len(pages),
        source.titled_form,
    )
    return source


def read_packet(paths: list[Path]) -> Packet:
    sources = [read_source(path, index) for index, path in enumerate(paths, 1)]
    forms = [source for source in sources if source.titled_form]
    logger.debug("packet.forms_identified forms=%d sources=%d", len(forms), len(sources))
    coverage = [
        Issue(
            code="unreadable_page",
            source_id=s.source_id,
            message=f"{s.source_id} physical page {p.number} has no readable text.",
        )
        for s in sources
        for p in s.pages
        if not p.text.strip()
    ]
    for issue in coverage:
        logger.debug("packet.coverage_issue source_id=%s code=unreadable_page", issue.source_id)
    if len(forms) != 1:
        logger.debug("packet.routing route=manual_review reason=form_count forms=%d", len(forms))
        message = (
            "No titled request form found." if not forms else "Multiple titled request forms found."
        )
        return Packet(
            sources=sources,
            form_source_id=None,
            form=None,
            essential_issues=[Issue(code="form_count", message=message)],
            optional_issues=[],
            coverage_issues=coverage,
        )
    form, essential, optional = parse_form(forms[0])
    logger.debug(
        "packet.routing route=model_assessment source_id=%s attachments=%d",
        forms[0].source_id,
        len(sources) - 1,
    )
    return Packet(
        sources=sources,
        form_source_id=forms[0].source_id,
        form=form,
        essential_issues=essential,
        optional_issues=optional,
        coverage_issues=coverage,
    )
