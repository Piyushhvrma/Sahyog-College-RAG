"""Loader resource limits for untrusted files and the chunk fields stored at ingestion."""
import io

import fitz
import mongomock
import pytest
from PIL import Image

import app.ingestion.loader as loader
from app.config.settings import Settings, get_settings
from app.drive.sync import run_sync
from app.ingestion.chunker import CHUNKER_VERSION
from app.ingestion.loader import ExtractionError, load_document, ocr_dpi
from app.vectorstore.mongo_client import CHUNKS, DOCUMENTS
from tests.test_sync_pipeline import FakeDrive, FakeEmbedder


def _blank_pdf(path, pages):
    d = fitz.open()
    for _ in range(pages):
        d.new_page(width=595, height=842)
    d.save(path)
    return path


def test_pdf_over_page_limit_fails_with_clear_error(tmp_path):
    pdf = _blank_pdf(tmp_path / "big.pdf", 3)
    with pytest.raises(ExtractionError, match="3 pages .*MAX_PDF_PAGES"):
        load_document(pdf, "pdf", Settings(_env_file=None, max_pdf_pages=2, ocr_enabled=False))


def test_ocr_stops_at_page_limit_and_logs_once(tmp_path, monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(loader, "configure_tesseract", lambda s: True)
    monkeypatch.setattr(loader, "_ocr_page",
                        lambda page, s: calls.append(page.number) or f"Scanned question text page {page.number}")
    pdf = _blank_pdf(tmp_path / "scan.pdf", 4)
    pages = load_document(pdf, "pdf", Settings(_env_file=None, ocr_enabled=True, max_ocr_pages=2))
    assert calls == [0, 1]
    assert [p.page_number for p in pages] == [1, 2] and all(p.ocr for p in pages)
    assert sum("OCR page limit" in r.message for r in caplog.records) == 1


def test_ocr_dpi_is_capped_for_huge_pages():
    assert ocr_dpi(595, 842, 25_000_000) == 200                       # A4 keeps full resolution
    dpi = ocr_dpi(5000, 5000, 25_000_000)
    assert dpi < 200 and (5000 / 72 * dpi) ** 2 <= 25_000_000
    assert ocr_dpi(1e7, 1e7, 25_000_000) == 36                         # never below a readable floor


def test_large_embedded_image_is_downscaled_before_ocr(monkeypatch):
    import pytesseract
    sizes = []
    monkeypatch.setattr(pytesseract, "image_to_string", lambda img, *a, **k: sizes.append(img.size) or "text")
    buf = io.BytesIO()
    Image.new("L", (2000, 2000), 255).save(buf, format="PNG")
    assert loader._ocr_image_bytes(buf.getvalue(), max_pixels=1_000_000) == "text"
    w, h = sizes[0]
    assert w * h <= 1_000_000 and w >= 900


def test_small_embedded_image_still_ignored(monkeypatch):
    import pytesseract
    monkeypatch.setattr(pytesseract, "image_to_string", lambda *a, **k: pytest.fail("must not OCR"))
    buf = io.BytesIO()
    Image.new("L", (100, 100), 255).save(buf, format="PNG")
    assert loader._ocr_image_bytes(buf.getvalue()) == ""


def test_limits_have_safe_defaults():
    s = Settings(_env_file=None)
    assert s.max_pdf_pages >= 60 and s.max_ocr_pages >= 60          # the largest indexed PDF has 60 pages
    assert s.ocr_max_pixels == 25_000_000


def test_sync_stores_structure_fields_and_keeps_approval_off(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIVE_ROOT_FOLDER_ID", "root")
    get_settings.cache_clear()
    drive = FakeDrive(tmp_path)
    drive.add_folder("root", "f1", "CSE")
    drive.add("f1", "A", "os paper.pdf", "application/pdf", "Q1. Explain deadlock prevention.")
    db = mongomock.MongoClient()["t"]
    run_sync(db, drive, FakeEmbedder(), progress=lambda m: None)
    ch = db[CHUNKS].find_one({"document_id": "A"})
    assert ch["chunker_version"] == CHUNKER_VERSION
    assert ch["question_numbers"] == ["Q1"] and "question" in ch["block_kinds"]
    assert ch["ocr"] is False and ch["extraction_quality"] == "good"
    assert ch["approved"] is False and db[DOCUMENTS].find_one({"file_id": "A"})["approved"] is False


def test_sync_measures_quality_of_a_garbled_text_layer(tmp_path, monkeypatch):
    """Scanned PDFs often embed a poor OCR text layer: such pages are read without OCR but are just as noisy, so the
    stored flag is measured, never assumed (ECE3.pdf pages 3-4 and 199 approved chunks were mislabelled "good")."""
    monkeypatch.setenv("DRIVE_ROOT_FOLDER_ID", "root")
    get_settings.cache_clear()
    drive = FakeDrive(tmp_path)
    drive.add_folder("root", "f1", "ECE")
    garbled = "Q1 Masimize Z = ?.r\", -r x: \"F -r-, srtbi*ct lu 3r, | .t3 ~|~ ©® §¶ {&r{g *xr *rr:-Z*g ¥€ ~~ |@|"
    drive.add("f1", "G", "scan.pdf", "application/pdf", garbled)
    db = mongomock.MongoClient()["t"]
    run_sync(db, drive, FakeEmbedder(), progress=lambda m: None)
    ch = db[CHUNKS].find_one({"document_id": "G"})
    assert ch["ocr"] is False and ch["extraction_quality"] in ("partial", "low")
    assert ch["approved"] is False
