"""Extract text from local files into a list of Page segments.

A "page" is a PDF page, a PPTX slide, a CSV row-block, or (for DOCX/TXT, which have no
reliable page numbers) a single segment with page_number=None. We never invent page numbers.
Large PDFs are processed page-by-page so memory stays flat.
"""
import csv
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from app.config.settings import Settings, get_settings

log = logging.getLogger(__name__)

MIN_CHARS_BEFORE_OCR = 40     # a PDF page with fewer extracted chars is treated as scanned
CSV_ROWS_PER_BLOCK = 40
# Embedded-image OCR fallback (used only when normal extraction/OCR yields no usable text):
MIN_IMAGE_PAGE_COVER = 0.25   # PDF: image must cover >= 25% of the page (skips logos/overlay tiles)
MIN_IMAGE_PX = 200            # image must be at least 200x200 px
MAX_DOCX_OCR_IMAGES = 40      # bound OCR work on a single DOCX


@dataclass
class Page:
    text: str
    page_number: Optional[int] = None   # PDF page / slide number (1-based) or None
    label: str = "page"                 # page | slide | rows | document
    ocr: bool = False


class ExtractionError(Exception):
    pass


def configure_tesseract(settings: Settings) -> bool:
    try:
        import pytesseract
    except ImportError:
        return False
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


OCR_DPI = 200


def ocr_dpi(width_pt: float, height_pt: float, max_pixels: int, dpi: int = OCR_DPI) -> int:
    """Render resolution for OCR: OCR_DPI unless the page is so large the bitmap would exceed max_pixels."""
    area_in = max(width_pt, 1.0) * max(height_pt, 1.0) / (72.0 * 72.0)
    limit = int((max_pixels / area_in) ** 0.5)
    return max(36, min(dpi, limit))


def _ocr_page(fitz_page, settings: Settings) -> str:
    import pytesseract
    from PIL import Image
    rect = fitz_page.rect
    pix = fitz_page.get_pixmap(dpi=ocr_dpi(rect.width, rect.height, settings.ocr_max_pixels))
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img)


def _visible_chars(text: str) -> int:
    return sum(1 for ch in (text or "") if not ch.isspace())


def _ocr_image_bytes(data: bytes, max_pixels: int = 25_000_000) -> str:
    """OCR one embedded image; images smaller than MIN_IMAGE_PX are ignored and very large ones are
    downscaled to at most max_pixels before OCR."""
    import pytesseract
    from PIL import Image
    with Image.open(io.BytesIO(data)) as img:
        if img.width < MIN_IMAGE_PX or img.height < MIN_IMAGE_PX:
            return ""
        if img.width * img.height > max_pixels:
            scale = (max_pixels / (img.width * img.height)) ** 0.5
            img.draft(img.mode, (int(img.width * scale), int(img.height * scale)))   # cheap JPEG downscale
            if img.width * img.height > max_pixels:
                img.thumbnail((int(img.width * scale), int(img.height * scale)))
        img.load()
        return pytesseract.image_to_string(img)


def _ocr_pdf_embedded_images(doc, page, path: Path, page_number: int, max_pixels: int = 25_000_000) -> str:
    """Fallback for scanned pages whose rendered-page OCR is empty (e.g. a small tiled overlay
    image confuses Tesseract). OCRs each large embedded image once, top-to-bottom."""
    area = page.rect.width * page.rect.height
    if area <= 0:
        return ""
    candidates, seen = [], set()
    for info in page.get_images(full=True):
        xref = info[0]
        if xref in seen:                         # the same image placed several times: OCR once
            continue
        seen.add(xref)
        rects = page.get_image_rects(xref)
        if not rects:
            continue
        rect = max(rects, key=lambda r: r.width * r.height)
        if rect.width * rect.height / area < MIN_IMAGE_PAGE_COVER:
            continue
        candidates.append((rect.y0, rect.x0, xref))
    texts = []
    for _, _, xref in sorted(candidates):
        try:
            text = _ocr_image_bytes(doc.extract_image(xref)["image"], max_pixels)
        except Exception as exc:  # unreadable/corrupt image: skip it, never fail the document
            log.warning("Embedded-image OCR failed on %s p%d (xref %d): %s", path.name, page_number, xref, exc)
            continue
        if text.strip():
            texts.append(text.strip())
    return "\n\n".join(texts)


def load_pdf(path: Path, settings: Settings) -> Iterator[Page]:
    import fitz  # PyMuPDF
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ExtractionError(f"Cannot open PDF: {exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise ExtractionError("PDF is password-protected")
    if doc.page_count > settings.max_pdf_pages:
        count = doc.page_count
        doc.close()
        raise ExtractionError(f"PDF has {count} pages (limit {settings.max_pdf_pages}, MAX_PDF_PAGES)")
    ocr_ready = settings.ocr_enabled and configure_tesseract(settings)
    ocr_warned = cap_warned = False
    ocr_done = 0
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            used_ocr = False
            if len(text.strip()) < MIN_CHARS_BEFORE_OCR and ocr_ready and ocr_done >= settings.max_ocr_pages:
                if not cap_warned:
                    log.warning("OCR page limit (%d, MAX_OCR_PAGES) reached in %s; later scanned pages "
                                "stay empty.", settings.max_ocr_pages, path.name)
                    cap_warned = True
            elif len(text.strip()) < MIN_CHARS_BEFORE_OCR:
                if ocr_ready:
                    ocr_done += 1
                    try:
                        text = _ocr_page(page, settings)
                        used_ocr = True
                    except Exception as exc:
                        log.warning("OCR failed on %s p%d: %s", path.name, i, exc)
                    if _visible_chars(text) < MIN_CHARS_BEFORE_OCR:
                        fallback = _ocr_pdf_embedded_images(doc, page, path, i, settings.ocr_max_pixels)
                        if _visible_chars(fallback) > _visible_chars(text):
                            text, used_ocr = fallback, True
                elif settings.ocr_enabled and not ocr_warned:
                    log.warning("Scanned pages found in %s but Tesseract is not available "
                                "(set TESSERACT_CMD). Those pages will be empty.", path.name)
                    ocr_warned = True
            if text.strip():
                yield Page(text=text, page_number=i, label="page", ocr=used_ocr)
    finally:
        doc.close()


def load_docx(path: Path, settings: Settings) -> Iterator[Page]:
    import docx
    try:
        d = docx.Document(str(path))
    except Exception as exc:
        raise ExtractionError(f"Cannot open DOCX: {exc}") from exc
    lines: list[str] = []
    for p in d.paragraphs:
        t = p.text.strip()
        if not t:
            continue
        style = (p.style.name or "") if p.style is not None else ""
        if style.lower().startswith("heading") or style.lower() == "title":
            lines.append(f"# {t}")
        else:
            lines.append(t)
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    text, used_ocr = "\n".join(lines), False
    # Image-only DOCX (e.g. phone photos of question papers pasted into Word): OCR the body
    # images in document order. Normal text DOCX files never reach this branch.
    if _visible_chars(text) < MIN_CHARS_BEFORE_OCR and settings.ocr_enabled and configure_tesseract(settings):
        ocr_texts = []
        for name, blob in _docx_body_images(d)[:MAX_DOCX_OCR_IMAGES]:
            try:
                t = _ocr_image_bytes(blob, settings.ocr_max_pixels)
            except Exception as exc:  # unreadable/corrupt image: skip it
                log.warning("Embedded-image OCR failed on %s (%s): %s", path.name, name, exc)
                continue
            if t.strip():
                ocr_texts.append(t.strip())
        if ocr_texts:
            text, used_ocr = "\n\n".join([t for t in [text] + ocr_texts if t.strip()]), True
    if text.strip():
        yield Page(text=text, page_number=None, label="document", ocr=used_ocr)


def _docx_body_images(d) -> list[tuple[str, bytes]]:
    """Image parts referenced from the document body, in document order, each part once."""
    from docx.oxml.ns import qn
    out, seen = [], set()
    for blip in d.element.body.iter(qn("a:blip")):
        rid = blip.get(qn("r:embed"))
        part = d.part.related_parts.get(rid) if rid else None
        if part is None or not str(getattr(part, "content_type", "")).startswith("image/"):
            continue
        name = str(part.partname)
        if name in seen:                         # the same image referenced twice: OCR once
            continue
        seen.add(name)
        out.append((name, part.blob))
    return out


def load_pptx(path: Path, settings: Settings) -> Iterator[Page]:
    from pptx import Presentation
    try:
        prs = Presentation(str(path))
    except Exception as exc:
        raise ExtractionError(f"Cannot open PPTX: {exc}") from exc
    for i, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        title_shape = slide.shapes.title
        if title_shape is not None and title_shape.has_text_frame and title_shape.text_frame.text.strip():
            parts.append(f"# {title_shape.text_frame.text.strip()}")
        for shape in slide.shapes:
            if shape is title_shape:
                continue
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    parts.append(t)
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            n = slide.notes_slide.notes_text_frame.text.strip()
            if n:
                parts.append(f"Notes: {n}")
        if parts:
            yield Page(text="\n".join(parts), page_number=i, label="slide")


def load_txt(path: Path, settings: Settings) -> Iterator[Page]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    else:
        raise ExtractionError("Cannot decode text file")
    if text.strip():
        yield Page(text=text, page_number=None, label="document")


def load_csv(path: Path, settings: Settings) -> Iterator[Page]:
    raw = path.read_bytes()
    text = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ExtractionError("Cannot decode CSV")
    reader = csv.reader(io.StringIO(text))
    header: list[str] | None = None
    block: list[str] = []
    start_row = 1
    row_no = 0
    for row in reader:
        if not any(c.strip() for c in row):
            continue
        row_no += 1
        if header is None:
            header = [c.strip() for c in row]
            continue
        pairs = [f"{h}: {c.strip()}" for h, c in zip(header, row) if c.strip()]
        if pairs:
            block.append("; ".join(pairs))
        if len(block) >= CSV_ROWS_PER_BLOCK:
            yield Page(text="\n".join(block), page_number=None, label=f"rows {start_row}-{row_no - 1}")
            block, start_row = [], row_no
    if block:
        yield Page(text="\n".join(block), page_number=None, label=f"rows {start_row}-{row_no - 1}")


LOADERS = {
    "pdf": load_pdf, "docx": load_docx, "gdoc": load_docx,
    "pptx": load_pptx, "gslides": load_pptx,
    "txt": load_txt, "csv": load_csv, "gsheet": load_csv,
}


def load_document(path: Path, kind: str, settings: Settings | None = None) -> list[Page]:
    settings = settings or get_settings()
    loader = LOADERS.get(kind)
    if loader is None:
        raise ExtractionError(f"Unsupported kind: {kind}")
    pages = list(loader(path, settings))
    if not pages:
        raise ExtractionError("No extractable text (empty or unreadable document)")
    return pages
