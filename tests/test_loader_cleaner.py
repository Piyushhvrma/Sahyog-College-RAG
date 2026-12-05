import fitz
import docx
from pptx import Presentation

from app.config.settings import get_settings
from app.ingestion.cleaner import clean_pages, clean_text, redact_contacts, redact_identifiers
from app.ingestion.loader import ExtractionError, Page, load_document
import pytest


def test_pdf_page_numbers(tmp_path):
    p = tmp_path / "a.pdf"
    d = fitz.open()
    for i in range(3):
        d.new_page().insert_text((72, 72), f"Content of page {i + 1} " * 10)
    d.save(p)
    pages = load_document(p, "pdf")
    assert [x.page_number for x in pages] == [1, 2, 3]
    assert "page 2" in pages[1].text


def test_scanned_pdf_uses_ocr(tmp_path):
    import shutil
    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1200, 400), "white")
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 60)
    except OSError:
        pytest.skip("no font")
    dr.text((40, 150), "ATTENDANCE SEVENTY FIVE", fill="black", font=font)
    png = tmp_path / "s.png"
    img.save(png)
    d = fitz.open()
    pg = d.new_page(width=600, height=200)
    pg.insert_image(pg.rect, filename=str(png))
    pdf = tmp_path / "scan.pdf"
    d.save(pdf)
    pages = load_document(pdf, "pdf")
    assert pages[0].ocr is True and "ATTENDANCE" in pages[0].text.upper()


def test_docx_headings_and_tables(tmp_path):
    p = tmp_path / "a.docx"
    d = docx.Document()
    d.add_heading("Attendance Policy", 1)
    d.add_paragraph("75 percent required.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Course", "Credits"
    d.save(p)
    pages = load_document(p, "docx")
    assert pages[0].page_number is None          # never invented
    assert "# Attendance Policy" in pages[0].text and "Course | Credits" in pages[0].text


def test_pptx_slide_numbers_and_notes(tmp_path):
    p = tmp_path / "a.pptx"
    prs = Presentation()
    for i in (1, 2):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = f"Slide {i}"
        s.placeholders[1].text = "body"
        s.notes_slide.notes_text_frame.text = f"note{i}"
    prs.save(p)
    pages = load_document(p, "pptx")
    assert [x.page_number for x in pages] == [1, 2] and "note2" in pages[1].text


def test_csv_header_pairing(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("Company,CTC\nAcme,12 LPA\nBeta,9 LPA\n", encoding="utf-8")
    pages = load_document(p, "csv")
    assert "Company: Acme; CTC: 12 LPA" in pages[0].text


def test_txt_encodings(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("café notice".encode("cp1252"))
    assert "caf" in load_document(p, "txt")[0].text


def test_empty_and_corrupt_raise(tmp_path):
    e = tmp_path / "e.txt"
    e.write_text("   ")
    with pytest.raises(ExtractionError):
        load_document(e, "txt")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(ExtractionError):
        load_document(bad, "pdf")


def test_clean_text():
    assert clean_text("exam-\nination  rules\x00") == "examination rules"
    assert clean_text("a\n\n\n\n\nb") == "a\n\nb"
    assert clean_text("text\nPage 3 of 10\nmore") == "text\nmore"


def test_repeated_headers_removed():
    pages = [Page(f"NIT RAIPUR HEADER\nunique body {i}\n", i + 1) for i in range(6)]
    out = clean_pages(pages)
    assert all("HEADER" not in p.text for p in out) and "unique body 3" in out[3].text


# --- student-identifier redaction (samples modelled on real OCR of scanned PYQs; numbers invented)
@pytest.mark.parametrize("raw, expected", [
    ("Roll No. — 25116083", "Roll No. — [REDACTED]"),
    ("Roll No- — 25116012", "Roll No- — [REDACTED]"),
    ("Roll No-- 25116087 Course: UG Code: MA101002MA",
     "Roll No-- [REDACTED] Course: UG Code: MA101002MA"),
    ("Date: 01.12.2025 Roll No: 25 1160§3", "Date: 01.12.2025 Roll No: [REDACTED]"),
    ("Roll No: - 25116083", "Roll No: - [REDACTED]"),
    ("ROLL NUMBER 21115033", "ROLL NUMBER [REDACTED]"),
    ("Rell Ny. - 25116099", "Rell Ny. - [REDACTED]"),          # OCR-mangled label
    ("R11 No- — 25116012", "R11 No- — [REDACTED]"),            # OCR-mangled label
    ("R00 No- — 25116012", "R00 No- — [REDACTED]"),            # OCR-mangled label (seen in pilot)
    ("Enrollment No: 0827CS221045", "Enrollment No: [REDACTED]"),
    ("Enrolment Number - 21115001", "Enrolment Number - [REDACTED]"),
    ("Registration No. 2021/NITRR/1234", "Registration No. [REDACTED]"),
    ("Reg. No: 21115001 Branch: IT", "Reg. No: [REDACTED] Branch: IT"),
    ("Candidate ID: XJ7781", "Candidate ID: [REDACTED]"),
    ("Student ID - 21115033", "Student ID - [REDACTED]"),
    ("Seat No 1045", "Seat No [REDACTED]"),
])
def test_student_identifiers_are_redacted(raw, expected):
    assert redact_identifiers(raw) == expected


@pytest.mark.parametrize("text", [
    "A beam has hinged support at A and roller support at B and is loaded as shown in Fig. 2.",
    "The list of approved candidates __ (is/are) displayed on the notice board.",
    "Outline the key steps a candidate should follow before an interview. (5 marks)",
    "Explain the registering system of single-phase energy meter with neat diagram.",
    "Roll a fair die 12 times and find the probability of exactly 3 sixes. [10]",
    "Course: UG Subject Code: MA101002MA Max Marks: 50 Time: 3 Hrs",
    "Date: 22.11.2025 Session July-December 2025 B. Tech II Semester",
    "Q.3 (a) Find the inverse of the 3x3 matrix. CO2 BL3 [8 Marks]",
    "Payroll number 4 in the table is missing.",
    "Exam venue: Room No. 204, Main Building",
    "Roll No:",                                    # label without a value stays as is
])
def test_academic_content_is_not_redacted(text):
    assert redact_identifiers(text) == text


def test_redaction_does_not_cross_lines():
    assert redact_identifiers("Roll No:\nQ1. Define entropy. (5)") == "Roll No:\nQ1. Define entropy. (5)"


def test_clean_text_applies_redaction():
    out = clean_text("NIT Raipur  End Semester Exam\nRoll No: 25116083\nQ1. Define a tree. (5 marks)")
    assert out == "NIT Raipur End Semester Exam\nRoll No: [REDACTED]\nQ1. Define a tree. (5 marks)"


# --- contact-detail redaction (formats modelled on the corpus audit; all values invented) ---
@pytest.mark.parametrize("raw, expected", [
    # staff submission / query addresses on digital-exam papers
    ("should be submitted to the email id -abcdefgh.min@nitrr.ac.in on or before 5:00 PM",
     "should be submitted to the email id -[REDACTED] on or before 5:00 PM"),
    ("should be submitted to the email id – rkverma.min@nitrr.ac.in on or before 1:00 PM",
     "should be submitted to the email id – [REDACTED] on or before 1:00 PM"),
    ("Send the PDF file by mail to someone.chem@nitrr.ac.in before 1:30 PM",
     "Send the PDF file by mail to [REDACTED] before 1:30 PM"),
    ("you can email the file to abc123@nitrr.ac.in. Subject line of your Email",
     "you can email the file to [REDACTED]. Subject line of your Email"),
    ("(2) Email ID: prof.name.mech2021@gmail.com within stipulated time",
     "(2) Email ID: [REDACTED] within stipulated time"),
    # OCR-distorted domains and labels
    ("E-mail: registrar@nitrrac.in", "E-mail: [REDACTED]"),
    ("Email: hod.mme@ritr.acin", "Email: [REDACTED]"),
    ("i mail:student.name@egmail.com", "i mail:[REDACTED]"),
    ("— & mail:Student.Name21@GMAIL.COM", "— & mail:[REDACTED]"),
    ("Mall. registrar@nitrr.ac.in", "Mall. [REDACTED]"),
    ("contact: student.name @ gmail . com", "contact: [REDACTED]"),         # OCR-spaced
    ("contact: student.name@g mail.com", "contact: [REDACTED]"),
    ("write to examcell @ nitrr . ac . in", "write to [REDACTED]"),
    # Indian mobile numbers
    ("Dr. A. B. Sharma/ 9876543210 / faculty@nitrr.ac.in", "Dr. A. B. Sharma/ [REDACTED] / [REDACTED]"),
    ("Mob: +91 98765 43210", "Mob: [REDACTED]"),
    ("Mobile- +91-9876543210.", "Mobile- [REDACTED]."),
    ("WhatsApp 919876543210", "WhatsApp [REDACTED]"),
    ("call 6123456789 for queries", "call [REDACTED] for queries"),
    # personal profile links (handle line carries the person's name)
    ("CONNECT. ME ON:\nmail:student.name@gmail.com\nLinkedin:https:// www.linkedin.com/in\n7426student_name",
     "CONNECT. ME ON:\nmail:[REDACTED]\nLinkedin:https:// www.linkedin.com/in/[REDACTED]"),
    ("www. linkedin.com/in / 7426student name\nNext question", "www. linkedin.com/in/[REDACTED]\nNext question"),
    ("profile: https://www.linkedin.com/in/student-name-123", "profile: https://www.linkedin.com/in/[REDACTED]"),
    ("€din:https:’/bit.ly /4abCdEf", "€din:https:’/bit.ly/[REDACTED]"),
])
def test_contact_details_are_redacted(raw, expected):
    assert redact_contacts(raw) == expected


@pytest.mark.parametrize("text", [
    "ensure that the email address ending with\n@nic.in are directed to their mail server",   # question text
    "Users with addresses ending in @nic.in must use the secure gateway.",
    "Fax: 0771-2254600 Phone: 0771-2252700",                       # institute landlines
    "phone: 91-771.2252700 Website: www.nitrr.ac.in",
    "Website: www.nitrr.ac.in G.E. Road, Raipur - 492010 (C.G.)",
    "Max Marks: 70 Time: 3 Hrs Subject Code: MA101002MA Date: 22.11.2025",
    "Q.5 Convert 1234567890 to binary and find the 2's complement of 4294967295.",
    "The population grew from 5123456789 to 5234567890 (not mobile: start with 5).",
    "Avogadro's number is 6.022 x 10^23 and c = 299792458 m/s.",
    "ISBN 9780131103627 and order id 98765432101234 are not phone numbers.",
    "Dr. A. B. Sharma, Department of Mining Engineering",           # names are kept
    "Explain the LinkedIn data model and the use of URL shorteners like bit.ly in analytics.",
    "Roll No: [REDACTED] Q1. Define a tree. (5 marks)",
])
def test_academic_content_is_not_contact_redacted(text):
    assert redact_contacts(text) == text


def test_clean_text_applies_both_redactions_in_order():
    raw = ("Roll No: 25116083\nFor any queries contact: Dr. A. B. Sharma / 9876543210 / ab.sharma@nitrr.ac.in\n"
           "Q1. Define a tree. (5 marks)")
    assert clean_text(raw) == ("Roll No: [REDACTED]\nFor any queries contact: Dr. A. B. Sharma / [REDACTED] / [REDACTED]\n"
                               "Q1. Define a tree. (5 marks)")


def test_contact_redaction_survives_page_cleaning():
    pages = clean_pages([Page(text="Q1 (5)\nmail: some.one@gmail.com", page_number=3, label=None, ocr=True)])
    assert pages[0].text == "Q1 (5)\nmail: [REDACTED]" and pages[0].page_number == 3


# --- embedded-image OCR fallback (offline: Tesseract is faked, rendered-page OCR is simulated) ---
import io as _io

from app.config.settings import Settings
from app.ingestion import loader as _loader

SCAN_TEXT = "National Institute of Technology Raipur Mid Semester Examination\nQ1. Explain recursion with an example. (5 marks)"


def _png(w, h, color="white"):
    from PIL import Image
    buf = _io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def fake_ocr(monkeypatch):
    """image_to_string answers by image size; records every call. Rendered-page OCR returns ''."""
    import pytesseract
    calls = []
    answers = {}

    def image_to_string(img, *a, **k):
        calls.append(img.size)
        ans = answers.get(img.size, "")
        if isinstance(ans, Exception):
            raise ans
        return ans
    monkeypatch.setattr(pytesseract, "image_to_string", image_to_string)
    monkeypatch.setattr(_loader, "configure_tesseract", lambda s: True)
    monkeypatch.setattr(_loader, "_ocr_page", lambda page, s: "")     # the observed failure mode
    return SimpleNamespaceLike(calls=calls, answers=answers)


class SimpleNamespaceLike:
    def __init__(self, **kw):
        self.__dict__.update(kw)


OCR_ON = Settings(_env_file=None, ocr_enabled=True, tesseract_cmd="")


def _scanned_pdf(tmp_path, pages):
    """pages: list of 'scan' | 'text'. A 'scan' page = full-page image + 9 tiny overlay tiles."""
    d = fitz.open()
    big, tile = _png(800, 1000), _png(214, 25, "gray")
    for kind in pages:
        pg = d.new_page(width=595, height=842)
        if kind == "text":
            pg.insert_text((72, 72), "Native text layer question paper content " * 3)
        else:
            pg.insert_image(fitz.Rect(20, 60, 575, 783), stream=big)
            for k in range(9):
                y = 40 + 90 * k
                pg.insert_image(fitz.Rect(400, y, 569, y + 20), stream=tile)
    p = tmp_path / "scan.pdf"
    d.save(p)
    return p


def test_pdf_fallback_ocrs_embedded_scan_when_page_ocr_is_empty(tmp_path, fake_ocr):
    fake_ocr.answers[(800, 1000)] = SCAN_TEXT
    pages = load_document(_scanned_pdf(tmp_path, ["scan"]), "pdf", OCR_ON)
    assert len(pages) == 1 and pages[0].page_number == 1 and pages[0].ocr is True
    assert pages[0].text == SCAN_TEXT.strip()
    assert (214, 25) not in fake_ocr.calls          # overlay tiles are never OCRed


def test_pdf_fallback_preserves_page_numbers_and_skips_text_pages(tmp_path, fake_ocr):
    fake_ocr.answers[(800, 1000)] = SCAN_TEXT
    pages = load_document(_scanned_pdf(tmp_path, ["text", "scan", "text"]), "pdf", OCR_ON)
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert [p.ocr for p in pages] == [False, True, False]
    assert fake_ocr.calls == [(800, 1000)]          # only the scanned page used OCR


def test_pdf_same_image_placed_twice_is_ocred_once(tmp_path, fake_ocr):
    fake_ocr.answers[(800, 1000)] = SCAN_TEXT
    d = fitz.open()
    pg = d.new_page(width=595, height=842)
    big = _png(800, 1000)
    pg.insert_image(fitz.Rect(0, 0, 595, 421), stream=big)
    xref = pg.get_images()[0][0]
    pg.insert_image(fitz.Rect(0, 421, 595, 842), xref=xref)
    p = tmp_path / "twice.pdf"
    d.save(p)
    pages = load_document(p, "pdf", OCR_ON)
    assert fake_ocr.calls == [(800, 1000)] and pages[0].text.count("Q1.") == 1


def test_pdf_fallback_not_used_when_page_ocr_works(tmp_path, fake_ocr, monkeypatch):
    monkeypatch.setattr(_loader, "_ocr_page", lambda page, s: SCAN_TEXT)
    monkeypatch.setattr(_loader, "_ocr_pdf_embedded_images",
                        lambda *a, **k: pytest.fail("fallback must not run when page OCR works"))
    pages = load_document(_scanned_pdf(tmp_path, ["scan"]), "pdf", OCR_ON)
    assert pages[0].text == SCAN_TEXT


def test_pdf_unreadable_embedded_image_is_skipped(tmp_path, fake_ocr):
    fake_ocr.answers[(800, 1000)] = OSError("broken image data")
    with pytest.raises(ExtractionError):            # no usable text anywhere: same outcome as before
        load_document(_scanned_pdf(tmp_path, ["scan"]), "pdf", OCR_ON)


def test_pdf_without_ocr_enabled_never_falls_back(tmp_path, fake_ocr):
    with pytest.raises(ExtractionError):
        load_document(_scanned_pdf(tmp_path, ["scan"]), "pdf", Settings(_env_file=None, ocr_enabled=False))
    assert fake_ocr.calls == []


def _docx_with_images(tmp_path, text, sizes, reuse_first=False):
    d = docx.Document()
    if text:
        d.add_paragraph(text)
    for i, (w, h) in enumerate(sizes):
        d.add_picture(_io.BytesIO(_png(w, h, ("white", "gray", "black")[i % 3])))
    if reuse_first:
        d.add_picture(_io.BytesIO(_png(*sizes[0], "white")))   # identical bytes -> same image part
    p = tmp_path / "img.docx"
    d.save(p)
    return p


def test_image_only_docx_is_ocred_in_document_order(tmp_path, fake_ocr):
    fake_ocr.answers[(900, 1200)] = "Q1. Define a class in C++."
    fake_ocr.answers[(910, 1210)] = "Q2. Explain friend function."
    pages = load_document(_docx_with_images(tmp_path, "PYQ", [(900, 1200), (910, 1210)]), "docx", OCR_ON)
    assert len(pages) == 1 and pages[0].page_number is None and pages[0].ocr is True
    assert pages[0].text == "PYQ\n\nQ1. Define a class in C++.\n\nQ2. Explain friend function."


def test_docx_repeated_image_is_ocred_once(tmp_path, fake_ocr):
    fake_ocr.answers[(900, 1200)] = "Q1. Define a class in C++."
    pages = load_document(_docx_with_images(tmp_path, "", [(900, 1200)], reuse_first=True), "docx", OCR_ON)
    assert fake_ocr.calls == [(900, 1200)] and pages[0].text.count("Q1.") == 1


def test_text_docx_never_uses_ocr(tmp_path, fake_ocr):
    text = "End Semester Examination 2022. Q1. Explain inheritance in C++ with an example."
    pages = load_document(_docx_with_images(tmp_path, text, [(900, 1200)]), "docx", OCR_ON)
    assert fake_ocr.calls == [] and pages[0].ocr is False and pages[0].text == text


def test_docx_unreadable_or_tiny_images_are_skipped(tmp_path, fake_ocr):
    fake_ocr.answers[(900, 1200)] = OSError("corrupt")
    with pytest.raises(ExtractionError):            # tiny logo ignored, corrupt image skipped, no text
        load_document(_docx_with_images(tmp_path, "", [(120, 40), (900, 1200)]), "docx", OCR_ON)
    assert (120, 40) not in fake_ocr.calls


def test_fallback_text_is_redacted_by_cleaning(tmp_path, fake_ocr):
    fake_ocr.answers[(900, 1200)] = "Roll No: 25116083\nQ1. Define a class in C++. (5 marks)"
    pages = clean_pages(load_document(_docx_with_images(tmp_path, "", [(900, 1200)]), "docx", OCR_ON))
    assert "25116083" not in pages[0].text and "Roll No: [REDACTED]" in pages[0].text
    assert "Q1. Define a class in C++. (5 marks)" in pages[0].text
