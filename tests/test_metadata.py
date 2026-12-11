from app.ingestion.metadata import content_hash, extract_metadata


def test_full_path():
    m = extract_metadata("CSE/Semester 5/Operating Systems/PYQ/2023-24", "CS-301 End Sem.pdf")
    assert m["branch"] == "CSE" and m["semester"] == 5
    assert m["subject"] == "Operating Systems" and m["academic_year"] == "2023-24"
    assert m["subject_code"] == "CS-301" and m["doc_type"] == "pyq"


def test_missing_stays_none_not_invented():
    m = extract_metadata("", "random.pdf")
    assert m == {"branch": None, "semester": None, "subject": None, "subject_code": None,
                 "academic_year": None, "study_year": None, "unit": None,
                 "chapter": None, "doc_type": None}


def test_semester_variants():
    assert extract_metadata("Sem 3", "x.pdf")["semester"] == 3
    assert extract_metadata("", "3rd sem notes.pdf")["semester"] == 3
    assert extract_metadata("", "Semester-8.pdf")["semester"] == 8
    assert extract_metadata("", "Semester 12.pdf")["semester"] is None  # out of range


def test_year_normalisation():
    assert extract_metadata("", "paper 2022-2023.pdf")["academic_year"] == "2022-23"
    assert extract_metadata("", "paper 2022_23.pdf")["academic_year"] == "2022-23"
    assert extract_metadata("", "DBMS 2024 PYQ.pdf")["academic_year"] == "2024"


def test_study_year_and_branch_are_separate_and_subject_skips_structure():
    metadata = extract_metadata(
        "2ND YEAR/3RD SEMESTER/COMPUTER SCIENCE & ENGINEERING/"
        "Subject-Wise Distribution/Operating Systems/PYQ/2023-24",
        "CS-301 End Sem.pdf",
    )
    assert metadata["study_year"] == 2
    assert metadata["branch"] == "CSE"
    assert metadata["semester"] == 3
    assert metadata["subject"] == "Operating Systems"
    assert metadata["academic_year"] == "2023-24"


def test_generic_folder_not_used_as_subject():
    assert extract_metadata("CSE/Sem 5/PYQ", "a.pdf")["subject"] is None


def test_doc_types():
    assert extract_metadata("Placements", "stats.pdf")["doc_type"] == "placement"
    assert extract_metadata("", "Attendance policy.pdf")["doc_type"] == "attendance"
    assert extract_metadata("Notices", "x.pdf")["doc_type"] == "notice"
    assert extract_metadata("", "collaboration notes.pdf")["doc_type"] == "notes"


def test_root_level_names_and_text_headings_infer_only_recognized_metadata():
    os_notes = extract_metadata("", "OS Unit 1.pdf")
    assert os_notes["subject"] == "Operating Systems"
    assert os_notes["unit"] == "1"

    dbms_pyq = extract_metadata("", "DBMS 2024 PYQ.pdf")
    assert dbms_pyq["subject"] == "Database Management Systems"
    assert dbms_pyq["doc_type"] == "pyq"
    assert dbms_pyq["academic_year"] == "2024"

    from_text = extract_metadata(
        "Random Download Folder",
        "material.pdf",
        "Subject: Computer Networks\nUNIT 2 - Routing basics\n",
    )
    assert from_text["subject"] == "Computer Networks"
    assert from_text["unit"] == "2"
    assert extract_metadata("", "material.pdf")["subject"] is None


def test_hash_stable():
    assert content_hash("a") == content_hash("a") != content_hash("b")


def test_multi_word_doc_type_keywords_match():
    # Regression: re.escape() escapes spaces, so .replace(" ", r"\s+") produced a literal
    # backslash and multi-word keywords ("question paper", "end sem", ...) never matched.
    for name in ("Maths Question Paper 2023.pdf", "OS End Sem 2022.pdf", "DS mid sem.pdf",
                 "Previous Year Papers.pdf", "rcc end  sem.pdf"):
        assert extract_metadata("", name)["doc_type"] == "pyq", name
    assert extract_metadata("3RD YEAR/5TH SEMESTER/MINING ENGINEERING/Question papers/End sem",
                            "Mine hazards.pdf")["doc_type"] == "pyq"
    assert extract_metadata("", "Class time table.pdf")["doc_type"] == "timetable"
    assert extract_metadata("", "Week 3 problem set.pdf")["doc_type"] == "assignment"
    # Word boundaries still apply to multi-word keywords.
    assert extract_metadata("", "weekend semester plan.pdf")["doc_type"] is None


# --- metadata corrections (2026-12-12 review) -------------------------------------------------------------
from app.ingestion.metadata import extract_doc_type, looks_like_exam_paper, strip_folder_ordinal  # noqa: E402

CBCS_PAPER = ("NATIONAL INSTITUTE OF TECHNOLOGY RAIPUR\nB. TECH. (VI SEMESTER), END SEMESTER DIGITAL EXAM, SPRING 2022\n"
              "BRANCH: MINING ENGINEERING (CBCS SCHEME)\nSubject: Advanced Coal Mine Planning - MI106201(MI)\n"
              "Max. Marks: 20\nExplain the contents of a Detail Project Report of an underground coal mine. [4]")


def test_cbcs_scheme_header_is_not_a_syllabus():
    m = extract_metadata("3RD YEAR/6TH SEMESTER/MINING ENGINEERING/6th sem question ppr",
                         "Advanced Coal Mine Planning (Spring 2022).pdf", CBCS_PAPER)
    assert m["doc_type"] == "pyq"
    assert extract_doc_type("Older Materials/3rd/MIning/Question Papers", "Geology-I CBCS Scheme.pdf") is None


def test_genuine_syllabus_documents_stay_syllabus():
    assert extract_doc_type("CSE/Sem 5", "Syllabus 2023.pdf") == "syllabus"
    assert extract_doc_type("", "B.Tech Scheme of Studies.pdf") == "syllabus"
    assert extract_doc_type("", "x.pdf", "Teaching Scheme and Credits") == "syllabus"
    syllabus_text = "SYLLABUS\nUnit I: Linked lists\nText Books: ...\nMax. Marks: 100 (End Semester Examination)"
    assert extract_metadata("CSE/Syllabus", "cse.pdf", syllabus_text)["doc_type"] == "syllabus"


def test_exam_paper_detected_from_printed_header_only_with_both_signals():
    assert looks_like_exam_paper("End Semester (Digital) Examination Spring 2022\nMax. Mks: 20\nQ.1 ...")
    assert looks_like_exam_paper("B. Tech First Semester\nMaximum marks: 15\nFirst MCQ Exam\nQ.1 ...")
    assert looks_like_exam_paper("Mid:Semester-Examination\nMax. Marks: 30")
    assert not looks_like_exam_paper("Examination schedule for all branches will be announced soon.")
    assert not looks_like_exam_paper("Unit I: marks distribution of internal assessment")
    assert not looks_like_exam_paper("x " * 4000 + "End Semester Examination Max. Marks: 20")   # beyond the header
    # a document type from the folder or file name always wins over the header rule
    assert extract_metadata("CSE/Sem 5/Notes", "unit1.pdf", "End Semester Examination\nMax. Marks: 20")[
        "doc_type"] == "notes"
    assert extract_metadata("", "random.pdf", "Linked lists and stacks without any header")["doc_type"] is None


def test_folder_ordinal_prefix_removed_from_subject_but_meaningful_numbers_kept():
    m = extract_metadata("3RD YEAR/5TH SEMESTER/ELECTRONICS AND COMMUNICATION ENGINEERING/01 Digital Communication",
                         "ECE5.pdf")
    assert m["subject"] == "Digital Communication"
    assert extract_metadata("4TH YEAR/7TH SEMESTER/ECE/sem7/04 Real Time Embedded Systems", "RTES.pdf")[
        "subject"] == "Real Time Embedded Systems"
    assert extract_metadata("3RD YEAR/6TH SEMESTER/ECE/03 MICROWAVE ENGG", "x.pdf")["subject"] == "MICROWAVE ENGG"
    for name, expected in [("01 Digital Communication", "Digital Communication"), ("2. Physics", "Physics"),
                           ("3) Maths", "Maths"), ("05_Operating system", "Operating system"),
                           ("3D Printing", "3D Printing"), ("5G Networks", "5G Networks"),
                           ("8085 Microprocessor", "8085 Microprocessor"), ("2 Stroke Engines", "2 Stroke Engines"),
                           ("Mathematics 2", "Mathematics 2"), ("Physics 1", "Physics 1"), ("01", "01")]:
        assert strip_folder_ordinal(name) == expected, name
    # an ordinal-prefixed generic folder is still skipped as a subject
    assert extract_metadata("CSE/Semester 5/01 PYQ/Operating Systems", "x.pdf")["subject"] == "Operating Systems"
