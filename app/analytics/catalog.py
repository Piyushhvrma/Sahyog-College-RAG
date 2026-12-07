"""Reviewed canonical subject catalogue for the approved PYQ corpus.

Built from the 433 subject strings printed in the exam headers of the approved corpus (audit 2026-12-07).
`headers` are regexes over a cleaned header string (lower case, letters, '&' for 'and'); they absorb OCR
variants seen in the corpus ("anplied chemistry", "mluid mechanics", "special stee"). Only defensible
variants are merged; genuinely different subjects stay separate (Physics I / Physics II / Applied Physics /
Physics of Materials; Mathematics I / Applied Mathematics I). Mappings marked `confidence="medium"` carry a
`note` and are reported as uncertain. Source records are never modified: the original header text is kept
next to every canonical name.

`aliases` match student queries (whole words, after cleaning); `abbreviations` match only as whole tokens and
only inside a PYQ/exam query (the router decides that). `ABSENT_SUBJECTS` are well-known subjects with no
approved paper, so a query such as "distributed systums" resolves to a definite "not found"."""
import difflib
import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Subject:
    name: str
    headers: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    abbreviations: tuple[str, ...] = ()
    confidence: str = "high"
    note: str = ""
    keywords: tuple[str, ...] = field(default=())   # phrases that identify related questions


def _s(name, headers, aliases=(), abbreviations=(), confidence="high", note="", keywords=()):
    return Subject(name, tuple(headers), tuple(aliases), tuple(abbreviations), confidence, note, tuple(keywords))


# Order matters: specific entries first (e.g. "physics of materials" before "physics").
SUBJECTS: tuple[Subject, ...] = (
    # ---- first year (common) ----
    _s("Applied Mathematics I", [r"applied\s+mathemati\w*\s+(?:dee\s+cs\s+)?i\b(?!i)", r"applied mathematics apail",
                                 r"applied mathematics may", r"applied maths pplie", r"applicd maths"],
       confidence="medium", note="older (pre-CBCS) scheme; OCR-damaged headers mapped by title"),
    _s("Applied Mathematics II", [r"applied\s+mathematics\s+ii\b"]),
    _s("Mathematics I", [r"\bmathemati\w*\s+i\b(?!i)", r"\bmathematics t\b", r"\bmathematics\s+i\s+common"],
       aliases=["mathematics 1", "maths 1", "maths i", "math 1", "m1"]),
    _s("Mathematics II", [r"\bmathematics\s+ii\b(?!i)"], aliases=["mathematics 2", "maths 2", "maths ii", "m2"]),
    _s("Mathematics III", [r"\bmathematics\s+(?:iii|ill)\b"], aliases=["mathematics 3", "maths 3", "maths iii", "m3"]),
    _s("Mathematics IV", [r"\bmathematics\s+iv\b"], aliases=["mathematics 4", "maths 4", "maths iv", "m4"]),
    _s("Mathematics (part not stated)", [r"^mathematics$", r"^mathematics (?:oh|tt)\b"], confidence="medium",
       note="header says only 'Mathematics'; the part (I-IV) is not printed or not readable"),
    _s("Physics of Materials", [r"\bphys\w*\s+of\s+materials"]),
    _s("Applied Physics", [r"applied\s+physic"]),
    _s("Physics I", [r"^physics\s+(?:i|t)\b(?!i)", r"^physics i\b"], aliases=["physics 1", "physics i"]),
    _s("Physics II", [r"^physics\s+(?:ii|il)\b"], aliases=["physics 2", "physics ii"]),
    _s("Physics (part not stated)", [r"^physics$", r"^physic$", r"^physics ae\b"], confidence="medium",
       note="header says only 'Physics'"),
    _s("Applied Chemistry", [r"\bap\w*\s+chem", r"\banplied chem", r"applied chen", r"subject applied chemistry"],
       aliases=["chemistry", "applied chem"]),
    _s("Basic Electrical Engineering", [r"\bbasic\s+(?:m?electrical|mlectrical)", r"\basic electrical",
                                        r"\bbasic electrical energy\b"],
       aliases=["basic electrical"], abbreviations=["BEE"],
       confidence="high", note="'Basic Electrical Energy' (2 headers) is an OCR misreading of the same title"),
    _s("Basic Electronics", [r"\bbasic\s+electronics", r"tectronics asic"]),
    _s("Basic Mechanical & Civil Engineering", [r"basic\s+mechanical\s*&\s*civil"]),
    _s("Basic Mechanical Engineering", [r"basic\s+mechanical\s+engineering"]),
    _s("Basic Civil Engineering", [r"basic\s+civil\s+engineering"]),
    _s("Basic Biomedical Engineering", [r"basic\s+biomedical\s+engin"]),
    _s("Basic Biosciences", [r"basic\s+bioscience"]),
    _s("Computer Programming Lab", [r"computer\s+programming\s+lab"]),
    _s("Computer Programming", [r"comput\w*\s*(?:pro\w*\s*)?(?:r?ogramm|gramming|programm)", r"\bcompu rogramming",
                                r"\buter programming", r"\bco er programming", r"\ban ol programming",
                                r"computer pro\w*\s+\w+\s+gramming"],
       aliases=["c programming", "c++ programming", "programming in c"],
       keywords=["c++", "class", "object", "pointer"]),
    _s("Computer Fundamentals & IT", [r"computer\s+fundamental"]),
    _s("Data Structures", [r"\bdata\s+structure"], aliases=["data structure", "data structures"],
       abbreviations=["DS"], keywords=["linked list", "stack", "queue", "binary tree"]),
    _s("Communication Skills", [r"communication\s+skill"], aliases=["communication skill"]),
    _s("Environment & Ecology", [r"\b[se]?nvironment\s*&\s*(?:ecol|keol)"],
       aliases=["environment and ecology", "environment ecology", "evs", "ecology"], abbreviations=["EVS"]),
    _s("Engineering Graphics", [r"engin\w*\s*&?\s*graph"], aliases=["engineering drawing"], abbreviations=["EG"]),
    _s("Engineering Mechanics", [r"engineering\s+mechanics"], abbreviations=["EM"]),
    # ---- IT / CSE ----
    _s("Operating Systems", [r"operating\s+system"], aliases=["operating system"], abbreviations=["OS"],
       keywords=["process", "deadlock", "scheduling", "semaphore", "paging"]),
    _s("Computer Organization", [r"computer\s+organi[sz]ation"], aliases=["computer organisation",
                                                                         "computer architecture"],
       abbreviations=["COA"]),
    _s("Database Management Systems", [r"database\s+management"], aliases=["database management system", "database"],
       abbreviations=["DBMS", "RDBMS"], keywords=["normal form", "sql", "transaction", "er diagram"]),
    _s("Internet & Web Technology", [r"internet\s*&\s*web"], aliases=["web technology"], abbreviations=["IWT"]),
    _s("Software Engineering", [r"software\s+engi", r"^software course$"], abbreviations=["SE"], confidence="medium",
       note="one header reads only 'Software ... Course' (OCR); mapped by the IT 4th-sem folder context"),
    _s("Theory of Computation", [r"theory\s+of\s+computation"], aliases=["automata"], abbreviations=["TOC", "TAFL"]),
    _s("Computer Communication Networks", [r"computer\s+communicat\w*\s+networks?"]),
    _s("Data Communication & Networks", [r"data\s+com\w*\s*&\s*netw"]),
    _s("Computer Networks", [r"computer\s+networks?"], aliases=["computer network", "networking"], abbreviations=["CN"],
       keywords=["tcp", "routing", "osi", "ip address"]),
    _s("Data Mining", [r"\bdata\s+mining"], abbreviations=["DM"]),
    _s("Design & Analysis of Algorithms", [r"design\s*&\s*analysis\s+of\s+algorit"],
       aliases=["design and analysis of algorithms", "algorithms"], abbreviations=["DAA", "ADA"]),
    _s("Digital Image Processing", [r"digital\s+image\s+processing"], aliases=["image processing"], abbreviations=["DIP"]),
    _s("Information Theory & Coding", [r"information\s+theory", r"lnformntlon\s+theory"], abbreviations=["ITC"]),
    _s("Artificial Intelligence & Machine Learning for Mechanical Engineers",
       [r"artificial\s+inte\w*\s*&\s*machine\s+learning\s+for\s+mechanical"]),
    _s("Introduction to AI & ML", [r"introduction\s+to\s+ai\s*&\s*ml"], aliases=["intro to ai ml"]),
    _s("Artificial Intelligence", [r"^artificial\s+intelligence$"], abbreviations=["AI"]),
    _s("Cellular & Mobile Computing", [r"cellular\s*&\s*mobile"]),
    _s("Compiler Design", [r"compiler\s+design"], aliases=["compiler"], abbreviations=["CD"]),
    _s("Computer Graphics", [r"computer\s+graphics"], abbreviations=["CG"]),
    _s("Cryptography & Network Security", [r"cryptography"], aliases=["network security", "cryptography"],
       abbreviations=["CNS"]),
    _s("Machine Learning", [r"^machine\s+learning"], abbreviations=["ML"]),
    _s("Quantum Computing", [r"quantum\s+computing"]),
    _s("Ad-hoc & Sensor Networks", [r"\bad\s+ho\w\s*&?\s*sensor"], aliases=["adhoc sensor networks",
                                                                        "ad hoc networks", "sensor networks"],
       abbreviations=["ASN"]),
    _s("Internet of Things", [r"internet\s+of\s+things"], aliases=["iot"], abbreviations=["IOT"]),
    _s("Neural Network & Fuzzy Logic", [r"neural\s+network\s*&\s*fuzzy", r"\bnn\s*&\s*fuzzy", r"^nnfl$"],
       aliases=["neural networks", "fuzzy logic"],
       abbreviations=["NNFL"]),
    _s("Text Mining", [r"\btext\s+mining"]),
    _s("Digital Logic Design", [r"^digital\s+logic\s+design"], abbreviations=["DLD"]),
    _s("Digital Electronics & Logic Design", [r"digital\s+electronics\s*&\s*logic"]),
    _s("Discrete Mathematics", [r"discrete\s+mathematics"], aliases=["discrete maths"]),
    _s("Discrete Structures", [r"discrete\s+structures"]),
    _s("Introduction to Unix", [r"introduction\s+to\s+unix"]),
    _s("Object Oriented Programming using Java", [r"object\s+oriented\s+programming"], aliases=["java", "oop"],
       abbreviations=["OOP", "OOPS"]),
    _s("Object Oriented Methodology", [r"object\s+oriented\s+methodology"], abbreviations=["OOM"]),
    # ---- ECE ----
    _s("Electronics Measurement & Instrumentation", [r"electronics\s+measurement"]),
    _s("Microelectronics Devices & Circuits", [r"microelectronics\s+devices"]),
    _s("Network Analysis & Synthesis", [r"network\s+analysis"]),
    _s("Signals & Systems", [r"signals\s*&\s*systems"]),
    _s("Analog Communication", [r"analog\s+communication"]),
    _s("Electromagnetic Field Theory", [r"electro\s*magnetic\s+field"], abbreviations=["EMFT", "EMT"]),
    _s("Linear Integrated Circuits & Applications", [r"linear\s+integrated"]),
    _s("Microprocessors & Microcontrollers", [r"microproc.*microcontroller"]),
    _s("Microprocessors", [r"^micropr\w*ss\w*rs?$", r"^microprocessors?$"]),
    _s("Optimization Techniques", [r"optimization\s+techniques"]),
    _s("Microwave Engineering", [r"microwave"]),
    _s("Soft Computing", [r"soft\s+computing"]),
    _s("VLSI Design", [r"vlsi"]),
    _s("Wireless Sensor Network", [r"wireless\s+sensor"]),
    _s("Wireless Communication", [r"wireles+\s+communication"]),
    _s("Computer Vision", [r"computer\s+vision"]),
    _s("Optical Communication", [r"optical\s+\w*ommunication"]),
    _s("Real Time Embedded Systems", [r"real\s+time\s+embedded"]),
    _s("Semiconductor Device Modelling", [r"semiconductor\s+device"]),
    # ---- EE ----
    _s("Analog Electronics", [r"^analog\s+electronics"]),
    _s("Electrical Measurement & Instrumentation", [r"electrical\s+measurement"]),
    _s("Electrical Power System", [r"^electrical\s+power\s+system"]),
    _s("Generation of Electrical Energy", [r"generation\s+of\s+electrical"]),
    _s("Utilization of Electrical Energy", [r"utilization\s+of\s+electrical"]),
    _s("Electrical Machines I", [r"electrical\s+machines?\s+i\b(?!i)"]),
    _s("Electrical Machines II", [r"electrical\s+machines?\s+ii\b(?!i)"]),
    _s("Electrical Machines III", [r"electrical\s+machines?\s+iii\b"]),
    _s("Electrical Machines (part not stated)", [r"^electrical\s+machines?(?:\s+nit)?$"], confidence="medium",
       note="header gives no part number"),
    _s("Data Science", [r"\bdat[ae]\s+science"]),
    _s("Digital Electronics & Embedded Systems", [r"digital\s+electronics\s*&\s*embedded"]),
    _s("Digital System Design", [r"digital\s+system\s+design"]),
    _s("Power System Analysis", [r"power\s+system\s+analysis"], abbreviations=["PSA"]),
    _s("Power System Protection & Switchgear", [r"power\s+system\s+protect"], abbreviations=["PSP"]),
    _s("Advanced Electric Drives", [r"advanced\s+electric\s+drives"]),
    _s("Biomedical Instrumentation", [r"biomed\w*\s*\w*instrumentation"]),
    _s("High Voltage Engineering", [r"high\s+voltage"]),
    _s("Simulation & Modeling of Electrical Systems", [r"simulation\s*&\s*modeling\s+of\s+electrical"]),
    _s("Installation, Maintenance & Testing of Electrical Apparatus", [r"installation\s+maintenance"]),
    _s("Introduction to Electric & Hybrid Vehicles", [r"electric\s*&\s*hev", r"hybrid\s*&\s*\w*lectric\s+vehicle"]),
    _s("Power Electronics Converters for Electric Vehicles", [r"power\s+(?:electronics\s+)?converters?\s+for\s+electric"]),
    _s("Modern Control System Engineering", [r"modern\s+control"]),
    _s("Control System Engineering", [r"control\s+system\s+engin"]),
    _s("Policy & Planning of Power System", [r"policy\s*&\s*planning"]),
    _s("Renewable & Distributed Energy Systems", [r"renewable\s*&\s*distributed"], abbreviations=["RDES"]),
    _s("Smart Grid Technology", [r"smart\s+grid"], abbreviations=["SGT"]),
    # ---- ME ----
    _s("Materials Science", [r"^materials\s+science"]),
    _s("Fluid Mechanics", [r"\b\w?l?uid\s+mechanics", r"\bfluid\s+mechanics"], abbreviations=["FM"]),
    _s("Fluid Machinery", [r"fluid\s+machinery"]),
    _s("Kinematics of Machines", [r"kinemati\w*\s+of\s+machine"], abbreviations=["KOM"]),
    _s("Composite Materials & Mechanics", [r"composite\s+materials\s*&\s*mechanics"]),
    _s("Dynamics & Vibration", [r"dynamics\s*&\s*vibrat"]),
    _s("Dynamics of Machines", [r"dynamics\s+of\s+machines"], abbreviations=["DOM"]),
    _s("Heat & Mass Transfer", [r"heat\s*&\s*mass\s+tra", r"&\s*mass\s+transfer\s+ne"], abbreviations=["HMT"]),
    _s("Industrial Engineering & Management", [r"industrial\s+engin\w*\s*&\s*management"], abbreviations=["IEM"]),
    _s("Machine Design II", [r"machine\s+design\s+ii"]),
    _s("Machine Design I", [r"machine\s+design\s+[il]\b(?!i)"]),
    _s("Machine Design", [r"^machine\s+des\w*n$", r"^machine\s+desion"], abbreviations=["MD"]),
    _s("Measurement & Control", [r"^measurement\s*&\s*contro"]),
    _s("Air Conditioning Techniques & System Design", [r"air\s+conditioning\s+techniques"]),
    _s("Refrigeration & Air Conditioning", [r"refrigeration\s*&\s*air", r"efri\w*\s*\w*\s*&\s*air\s+conditioning",
                                            r"braseriberation\s*&\s*air"], abbreviations=["RAC"]),
    _s("Additive Manufacturing of Materials", [r"additive\s+manufacturing\s+of\s+materials"]),
    _s("Additive Manufacturing", [r"^additive\s+manufacturing$"]),
    _s("Operation Research", [r"operations?\s+research"]),
    _s("Power Plant Engineering", [r"power\s+plant\s+engineering"], abbreviations=["PPE"]),
    _s("Smart Materials & Systems", [r"smart\s+materials"]),
    _s("Turbo Machinery", [r"turbo\s+machinery"]),
    _s("Air & Noise Pollution Control", [r"air\s*&\s*noise\s+pollution"]),
    _s("Air Pollution Control", [r"^air\s+pollution\s+control"]),
    _s("Production & Operations Management", [r"production\s*&\s*operations"]),
    _s("Tribology", [r"tribology"]),
    _s("Finite Element Method", [r"finite\s+element"], abbreviations=["FEM"]),
    _s("Manufacturing Science II", [r"manufacturing\s+science\s+(?:ii|it)\b"]),
    _s("Manufacturing Science", [r"^manufacturing\s+science$"]),
    # ---- CE ----
    _s("Advanced Design of Reinforced Concrete Structures", [r"advanced\s+design\s+of\s+reinforced"]),
    _s("Design of Reinforced Concrete Structures", [r"design\s+of\s+reinforced"], abbreviations=["DRCS", "RCC"]),
    _s("Design of Steel Structures", [r"design\s+of\s+steel"]),
    _s("Prestressed Concrete", [r"prestress"]),
    _s("Geotechnical Engineering II", [r"geotech\w*\s+\w*ngineering\s+ii\b"]),
    _s("Geotechnical Engineering I", [r"geotech\w*\s+\w*ngineering\s+i\b(?!i)"]),
    _s("Geotechnical Engineering (part not stated)", [r"^geotech\w*\s+\w*ngineering$",
                                                     r"^geotechnical engineering total$"], confidence="medium"),
    _s("Highway & Railway Engineering", [r"highway\s*&\s*railway"], abbreviations=["HRE"]),
    _s("Project Planning & Management", [r"project\s+planning"]),
    _s("Structural Analysis II", [r"structural\s+analysis\s+ii"]),
    _s("Structural Analysis I", [r"structural\s+analysis\s+i\b(?!i)"]),
    _s("Advanced Hydrology", [r"advanced\s+hydrology"]),
    _s("Advanced Pavement Engineering", [r"advanced\s+pavement"]),
    _s("Construction Planning & Management", [r"construction\s+planning"]),
    _s("Construction Management", [r"^construction\s+management"]),
    _s("Organizational Behavior", [r"organi[sz]ational\s+behavio"]),
    _s("Environmental Engineering I", [r"environmental\s+engineering\s+i\b"]),
    _s("Quantity Surveying, Cost Estimation & Valuation", [r"quantity\s+surveying"]),
    _s("Transportation Planning & Management", [r"transportation\s+planning"]),
    # ---- CHE ----
    _s("Chemical Reaction Engineering II", [r"chemical\s+reaction\s+engineering\s+ii"]),
    _s("Chemical Reaction Engineering", [r"chemical\s+reaction\s+engineering"], abbreviations=["CRE"]),
    _s("Mass Transfer II", [r"^mass\s+transfer\s+ii"]),
    _s("Material Technology", [r"material\s+technology"]),
    _s("Process Equipment Design I", [r"process\s+equipment\s+design"]),
    _s("Deep Learning", [r"deep\s+learning"]),
    _s("Fluidization Engineering", [r"fluidization"]),
    _s("Plant Design & Costing", [r"plant\s+design"]),
    _s("Process Modelling & Simulation", [r"process\s+modell?ing"]),
    # ---- Mining ----
    _s("Basics of Mining Engineering", [r"basics?\s+of\s+mining"]),
    _s("Engineering Materials", [r"^engineering\s+materials"]),
    _s("Mine Environment II", [r"mine\s+environment\s+(?:ii|il)\b"]),
    _s("Mine Environment I", [r"mine\s+environment\s+i\b(?!i)"]),
    _s("Minerals, Ores Beneficiation & Refractories", [r"minerals\s+ores"]),
    _s("Underground Mining Machinery II", [r"underground\s+mining\s+machinery\s+ii"]),
    _s("Underground Mining Machinery I", [r"underground\s+mining\s+machinery(?:\s+i\b(?!i)|$)"]),
    _s("Basic Mine Surveying", [r"basic\s+min\w\s+surve"]),
    _s("Advanced Mine Survey", [r"advanced\s+mine\s+survey"]),
    _s("Geology II", [r"^geology\s+ii\b"]),
    _s("Geology I", [r"^geology(?:\s+i\b(?!i)|$)"]),
    _s("Surface Mining", [r"^surface\s+mining"]),
    _s("Advanced Surface Mining", [r"advanced\s+surface\s+mining"]),
    _s("Blasting Technology", [r"blasting\s+technology"]),
    _s("Mine Hazards & Rescue", [r"mine\s+hazards"]),
    _s("Process Economics & Management", [r"process\s+economics"]),
    _s("Remote Sensing & GIS", [r"remote\s+sensing"], abbreviations=["GIS"]),
    _s("Rock Mechanics", [r"rock\s+mechanics"]),
    _s("Strata Control", [r"strata\s+control"]),
    _s("Underground Metal Mining", [r"und\s?\w*rground\s+metal\s+mining"], abbreviations=["UMM"]),
    _s("Advanced Coal Mine Planning", [r"advanced\s+coal\s+mine"]),
    _s("Computer Applications in Mining", [r"computer\s+applications\s+in\s+mining"]),
    _s("Mineral Processing", [r"mineral\s+processing"]),
    _s("Mining Legislation & Safety", [r"mining\s+legislation"]),
    _s("Environmental Impact Assessment & Environmental Management", [r"environmental\s+impact"], abbreviations=["EIA"]),
    _s("Mine Closure Planning", [r"mine\s+closure"]),
    _s("Mine Economics", [r"mine\s+economics"]),
    _s("Mine Systems Engineering", [r"mine\s+systems?\s+engineering"]),
    # ---- MME ----
    _s("Transport Phenomena in Metallurgical Processes", [r"transport\s+phenomena"]),
    _s("Introduction to Sociology", [r"introduction\s+to\s+sociology"]),
    _s("Light Metals & Alloys", [r"light\s+me\w*ls\s*&?\s*alloys"], confidence="medium",
       note="header OCR reads 'Light Meals Alloys'"),
    _s("Materials Characterization", [r"materials\s+characteri"]),
    _s("Metals Joining", [r"metals?\s+joining"]),
    _s("Non Destructive Testing", [r"non\s+destructive"], abbreviations=["NDT"]),
    _s("Special Steels & Alloys", [r"special\s+stee"]),
    _s("Liquid Metal Engineering", [r"i?quid\s+metal\s+engineering", r"liquid\s+rine\s+engineering"]),
    _s("Metal Forming Processes", [r"metal\s+forming"]),
    _s("Nuclear Materials", [r"nuclear\s+materials"]),
    _s("Polymer, Ceramic & Composite Materials", [r"polymer\s+ceramic"]),
    _s("X-Ray Diffraction & Electron Microscopy", [r"\bray\s+diffraction"]),
    _s("Materials Thermodynamics & Kinetics", [r"materials\s+thermodynamics"]),
    # ---- BT ----
    _s("Biochemistry", [r"^biochemistry"]),
    _s("Biophysical Techniques", [r"biophysical\s+techniques"]),
    _s("Bioprocess Calculations", [r"bioprocess\s+calculations"]),
    _s("Animal Cell & Plant Tissue Culture", [r"animal\s+cell"]),
    _s("Cell & Molecular Biology", [r"cell\s*&\s*molecular"]),
    _s("Genetics", [r"^genetics$"]),
    _s("Bioinformatics", [r"^bioinformatics"]),
    _s("Environmental Biotechnology", [r"environmental\s+bio"]),
    _s("Food Biotechnology", [r"food\s+biotec"]),
    _s("Recombinant DNA Technology", [r"recombinant\s+dna"]),
    _s("Introduction to Business Management", [r"introduction\s+to\s+busine"], confidence="medium",
       note="header OCR damaged ('busine ss manz')"),
    _s("Microbial Biotechnology", [r"microbial\s+biotech"]),
    _s("Nanobiotechnology", [r"nanobiotechnology"]),
    _s("Unit Operations", [r"^unit\s+operations"]),
)

# Well-known subjects that have no approved paper in the corpus (audit 2026-12-07). A query naming one of
# them resolves to a definite "no matching paper"; `related` phrases find related questions elsewhere.
ABSENT_SUBJECTS: tuple[Subject, ...] = (
    _s("Distributed Systems", [], aliases=["distributed system", "distributed systems", "distributed computing",
                                           "distributed database", "distributed databases"],
       keywords=["distributed system", "distributed computing", "peer to peer", "middleware", "mutual exclusion",
                 "remote procedure call", "logical clock"]),
    _s("Cloud Computing", [], aliases=["cloud computing"], keywords=["cloud"]),
    _s("Big Data Analytics", [], aliases=["big data", "big data analytics"], keywords=["big data", "hadoop"]),
    _s("Blockchain Technology", [], aliases=["blockchain"], keywords=["blockchain"]),
    _s("Natural Language Processing", [], aliases=["natural language processing"], abbreviations=["NLP"],
       keywords=["natural language"]),
    _s("Computer Architecture (advanced)", [], aliases=["advanced computer architecture"]),
)

BY_NAME = {s.name: s for s in SUBJECTS + ABSENT_SUBJECTS}
_COMPILED = [(s, [re.compile(h) for h in s.headers]) for s in SUBJECTS]


def clean_header(raw: str) -> str:
    """Lower case, letters only, 'and' -> '&', OCR roman numerals at the end normalised."""
    s = re.sub(r"\(.*?\)", " ", raw.lower())
    s = re.sub(r"[^a-z& ]+", " ", s).replace(" and ", " & ")
    s = " ".join(w for w in s.split() if len(w) > 1 or w in ("i", "&", "t"))
    s = re.sub(r"\b(?:il|ll)$", "ii", s)
    s = re.sub(r"\bill$", "iii", s)
    return s.strip(" &")


def match_header(raw: str) -> Optional[Subject]:
    """Canonical subject for a printed header string, or None (never guessed)."""
    text = clean_header(raw)
    if len(text) < 3:
        return None
    for subject, patterns in _COMPILED:
        if any(p.search(text) for p in patterns):
            return subject
    return None


def _norm_query(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9+]+", text.lower()))


# Abbreviations that are also ordinary words ("oops", "bee", "dip", "umm"): capitals only.
_WORD_LIKE = {"OOP", "OOPS", "UMM", "DIP", "BEE", "DOM", "FEM", "PPE", "ADA", "EVS"}

_GENERIC = {"pyq", "pyqs", "paper", "papers", "question", "questions", "exam", "end", "mid", "sem", "semester",
            "previous", "year", "subject", "subjects", "nit", "raipur", "all", "any", "other", "show", "list",
            "most", "repeated", "repeat", "topics", "topic", "prepare", "first", "which", "what", "the", "of",
            "in", "for", "and", "do", "teachers", "teacher", "compare", "year", "wise", "only", "branch", "about"}


# A bare family word ("physics papers", "maths PYQs") names several distinct subjects; analytics then
# covers the whole family instead of guessing one member.
FAMILIES = {
    "physics": ("Physics I", "Physics II", "Applied Physics", "Physics (part not stated)"),
    "mathematics": ("Mathematics I", "Mathematics II", "Mathematics III", "Mathematics IV",
                    "Applied Mathematics I", "Applied Mathematics II", "Mathematics (part not stated)"),
    "electrical machines": ("Electrical Machines I", "Electrical Machines II", "Electrical Machines III",
                            "Electrical Machines (part not stated)"),
}
FAMILY_WORDS = {"physics": "physics", "maths": "mathematics", "math": "mathematics", "mathematics": "mathematics",
                "electrical machines": "electrical machines", "electrical machine": "electrical machines"}


def resolve_query(text: str) -> dict:
    """Find the subject a student query names. Returns {"subject", "absent", "match", "candidates"}.

    Order: catalogue alias/name phrase, then abbreviation token (capitals for two-letter ones), then a bare
    family word (all members), then fuzzy match of query word n-grams against names/aliases (OCR/typo
    tolerant, ratio >= 0.85)."""
    q = _norm_query(text)
    if not q:
        return {"subject": None, "absent": False, "match": None, "candidates": []}
    padded = f" {q} "
    phrase_hits = []
    for s in SUBJECTS + ABSENT_SUBJECTS:
        for phrase in (s.name, *s.aliases):
            p = _norm_query(phrase.replace("&", " "))
            p2 = _norm_query(phrase.replace("&", " and "))
            for cand in {p, p2}:
                if cand and f" {cand} " in padded:
                    phrase_hits.append((len(cand), s))
    if phrase_hits:
        best = max(phrase_hits, key=lambda x: x[0])[1]
        return {"subject": best.name, "absent": best in ABSENT_SUBJECTS, "match": "name", "candidates": [best.name]}
    tokens = set(re.findall(r"[A-Za-z0-9]+", text))
    lowered = {t.lower() for t in tokens}
    # Two-letter abbreviations ("DS", "OS", "CN", "AI") count only when typed in capitals; longer ones
    # ("dbms", "daa", "iot") are distinctive enough to match in any case.
    abbr = list(dict.fromkeys(
        s for s in SUBJECTS + ABSENT_SUBJECTS for a in s.abbreviations
        if (a in tokens) or (len(a) >= 3 and a not in _WORD_LIKE and a.lower() in lowered)))
    # "DS" is ambiguous with Distributed Systems: "distributed" in the query is handled by the phrase pass.
    if len(abbr) == 1:
        s = abbr[0]
        return {"subject": s.name, "absent": s in ABSENT_SUBJECTS, "match": "abbreviation", "candidates": [s.name]}
    if len(abbr) > 1:
        return {"subject": None, "absent": False, "match": "ambiguous", "candidates": [s.name for s in abbr]}
    for word, family in sorted(FAMILY_WORDS.items(), key=lambda x: -len(x[0])):
        if f" {word} " in padded:
            return {"subject": None, "absent": False, "match": "family", "candidates": list(FAMILIES[family])}
    words =[w for w in q.split() if w not in _GENERIC and not w.isdigit() and len(w) > 1]
    grams = {" ".join(words[i:i + n]) for n in (2, 3, 4) for i in range(len(words) - n + 1)} | set(words)
    best, best_ratio = None, 0.0
    for s in SUBJECTS + ABSENT_SUBJECTS:
        for phrase in (s.name, *s.aliases):
            p = _norm_query(phrase.replace("&", " "))
            if len(p) < 6:
                continue
            for g in grams:
                r = difflib.SequenceMatcher(None, g, p).ratio()
                if r > best_ratio:
                    best, best_ratio = s, r
    if best and best_ratio >= 0.85:
        return {"subject": best.name, "absent": best in ABSENT_SUBJECTS, "match": f"fuzzy({best_ratio:.2f})",
                "candidates": [best.name]}
    return {"subject": None, "absent": False, "match": None, "candidates": []}


def catalogue_summary() -> list[dict]:
    return [{"name": s.name, "aliases": list(s.aliases), "abbreviations": list(s.abbreviations),
             "confidence": s.confidence, "note": s.note} for s in SUBJECTS]
