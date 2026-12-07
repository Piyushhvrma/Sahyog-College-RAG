"""Curated topic labels for subjects with enough approved papers to make recurrence meaningful.

A topic is present in a paper when one of that paper's question texts matches the topic pattern. Topic
recurrence is always reported as "distinct papers containing the topic", never as chunk or keyword counts.
Subjects without a curated list fall back to automatically detected key phrases, clearly labelled as such."""
import re

T = dict[str, str]

TOPICS: dict[str, T] = {
    "Data Structures": {
        "Searching (linear / binary search)": r"linear\s+search|binary\s+search(?!\s+tree)",
        "Sorting algorithms": r"bubble\s*sort|insertion\s*sort|selection\s*sort|quick\s*sort|merge\s*sort|heap\s*sort|radix\s*sort|\bsort(?:ing)?\b",
        "Linked lists": r"linked\s*list",
        "Stacks and expression conversion": r"\bstacks?\b|infix|postfix|prefix\s+(?:expression|notation)|\bpush\b|\bpop\b",
        "Queues (circular / priority / deque)": r"\bqueues?\b|dequeue|enqueue|\bdeque\b",
        "Trees and traversals": r"binary\s+tree|tree\s+traversal|inorder|in-order|preorder|pre-order|postorder|post-order|complete\s+binary|full\s+binary|strict\s+binary",
        "BST and AVL trees": r"binary\s+search\s+tree|\bbst\b|\bavl\b|rotations?",
        "Graphs (BFS / DFS / representation)": r"\bgraphs?\b|\bbfs\b|\bdfs\b|breadth\s+first|depth\s+first|adjacency",
        "Hashing": r"\bhash",
        "Recursion and Tower of Hanoi": r"recursi|tower\s+of\s+hanoi",
        "Arrays and sparse matrices": r"sparse\s+matrix|\barrays?\b|row[\s-]major|column[\s-]major",
        "Complexity analysis": r"time\s+complexity|space\s+complexity|big[\s-]?o\b|asymptotic",
        "Heaps": r"\bheaps?\b(?!\s*sort)|min[\s-]heap|max[\s-]heap",
    },
    "Computer Programming": {
        "Classes, objects and constructors": r"\bclass(?:es)?\b|\bobjects?\b|constructor|destructor",
        "Inheritance": r"inherit",
        "Polymorphism and overloading": r"overload|polymorph|virtual\s+function|overrid",
        "Friend functions": r"friend\s+function",
        "Pointers and references": r"pointer|reference\s+variable",
        "Arrays and strings": r"\barrays?\b|\bstrings?\b",
        "Loops and patterns": r"\bloops?\b|pattern|for\s+loop|while\s+loop",
        "Functions and recursion": r"\bfunctions?\b|recursi",
        "File handling": r"file\s+handling|\bfiles?\b.*\b(?:read|write)",
        "Exception handling and templates": r"exception|template",
        "Operators and data types": r"\boperators?\b|data\s+types?",
    },
    "Environment & Ecology": {
        "Ecosystems, food chains and pyramids": r"food\s+(?:chain|web)|ecological\s+pyramid|ecosystem",
        "Natural resources (mineral, energy, water)": r"mineral\s+resources|energy\s+resources|natural\s+resources|conventional\s+energy",
        "Water quality and treatment": r"water\s+quality|waste\s*water|\bbod\b|\bcod\b|water\s+treatment|drinking\s+water",
        "Air pollution, acid rain and ozone": r"acid\s+rain|ozone|air\s+pollution|greenhouse|global\s+warming",
        "Environmental impact assessment": r"impact\s+assessment|\beia\b",
        "Solid waste management": r"solid\s+waste",
        "Biodiversity and conservation": r"biodiversity|conservation",
        "Instrumental analysis (AAS, spectroscopy)": r"atomic\s+absorption|spectro",
        "Noise and soil pollution": r"noise|soil\s+pollution",
    },
    "Applied Chemistry": {
        "Water analysis (hardness, alkalinity)": r"hardness|alkalinity|water\s+sample|phenolphthalein|methyl\s+orange",
        "Fuels (coal analysis, calorific value)": r"coal|calorific|proximate|ultimate\s+analysis|fuel|flue\s+gas",
        "Corrosion": r"corrosion",
        "Phase rule": r"phase\s+rule|phase\s+diagram",
        "Polymers": r"polymer",
        "Lubricants": r"lubricant",
        "Electrochemistry and batteries": r"electrochem|battery|batteries|electrode",
        "Spectroscopy": r"spectro",
    },
    "Physics I": {
        "Relativity": r"relativ|lorentz|frame\s+s\b|length\s+contraction|time\s+dilation",
        "Quantum mechanics": r"wave\s+function|schr[oö]dinger|uncertainty|de\s+broglie|quantum|potential\s+well|particle\s+in\s+a\s+box",
        "Optics (interference, diffraction, polarisation)": r"interference|diffraction|grating|polari[sz]|newton.?s\s+rings|spectral\s+lines",
        "Lasers and fibre optics": r"laser|optical\s+fib|fibre|fiber|numerical\s+aperture",
        "Dielectrics and magnetism": r"dielectric|permittivity|polari[sz]ation\s+vector|magnetic|ferromagnet|hysteresis",
        "Superconductivity": r"superconduct|critical\s+(?:current|temperature|field)",
        "Semiconductors": r"semiconductor|fermi|band\s+gap",
    },
    "Mathematics I": {
        "Differential equations": r"differential\s+equation|variation\s+of\s+parameters|\bsolve\b.*\bdx\b|\bd\s*y\s*/\s*d\s*x|wronskian",
        "Matrices and linear systems": r"matri|eigen|rank\b|system\s+of\s+(?:linear\s+)?equations|consistent|infinite\s+number\s+of\s+solutions",
        "Multiple integrals and area": r"double\s+integral|triple\s+integral|area\s+(?:included|bounded|between)|change\s+the\s+order|jacobian",
        "Series and convergence": r"converge|series|taylor|maclaurin",
        "Partial differentiation": r"partial\s+deriv|euler.?s\s+theorem|maxima|minima|homogeneous\s+function",
        "Vector calculus": r"gradient|divergence|curl|line\s+integral|green.?s\s+theorem|stokes|gauss",
        "Beta and gamma functions": r"beta|gamma\s+function",
    },
    "Basic Electrical Engineering": {
        "DC network analysis (nodal / mesh / theorems)": r"nodal|mesh|thevenin|norton|superposition|maximum\s+power|kirchhoff",
        "AC circuits and phasors": r"\bac\b|phasor|power\s+factor|impedance|resonance|rms",
        "Three-phase systems": r"three[\s-]phase|star|delta",
        "Transformers": r"transformer",
        "Electrical machines (DC / induction)": r"dc\s+(?:motor|generator|machine)|induction\s+motor|synchronous",
        "Power generation and transmission": r"renewable|substation|transmission|generation",
    },
    "Design & Analysis of Algorithms": {
        "Recurrences (master / recursion tree / substitution)": r"recurrence|master\s+(?:method|theorem)|recursion\s+tree|substitution\s+method",
        "Asymptotic notation": r"asymptotic|big[\s-]?o|omega|theta",
        "Divide and conquer / sorting": r"divide\s+and\s+conquer|merge\s*sort|quick\s*sort|strassen",
        "Greedy algorithms": r"greedy|huffman|knapsack|activity\s+selection|kruskal|prim",
        "Dynamic programming": r"dynamic\s+programming|longest\s+common|matrix\s+chain|0/1|optimal\s+binary",
        "Graph algorithms (shortest paths, MST)": r"dijkstra|bellman|floyd|shortest\s+path|spanning\s+tree",
        "Backtracking / branch and bound": r"backtrack|n[\s-]queen|branch\s+and\s+bound|travel+ing\s+salesman",
        "NP-completeness": r"\bnp\b|np[\s-]complete|np[\s-]hard|reducib",
    },
    "Computer Networks": {
        "Congestion and flow control": r"congestion|flow\s+control|sliding\s+window|tcp\s+header",
        "IP addressing and subnetting": r"ip\s+address|subnet|cidr|ipv4|ipv6|addresses",
        "Routing": r"routing|distance\s+vector|link\s+state|dijkstra",
        "DNS and application layer": r"\bdns\b|http|smtp|application\s+layer|peer\s+to\s+peer",
        "Error detection (CRC, checksum)": r"\bcrc\b|checksum|hamming|error\s+detection",
        "OSI / TCP-IP models": r"\bosi\b|tcp/ip|layers?",
        "MAC and LAN protocols": r"\bmac\b|csma|aloha|ethernet",
    },
    "Artificial Intelligence": {
        "Search strategies": r"\bsearch|a\*|heuristic|hill\s+climbing|bfs|dfs",
        "Constraint satisfaction / cryptarithmetic": r"constraint|cryptarithmetic",
        "Game playing (minimax, alpha-beta)": r"game|minimax|alpha[\s-]beta",
        "Knowledge representation and logic": r"predicate|propositional|resolution|knowledge\s+representation|first\s+order",
        "Problem characteristics / production systems": r"problem\s+characteristics|production\s+system|state\s+space",
    },
    "Compiler Design": {
        "Parsing (LL / LR / parsing tables)": r"pars|ll\(1\)|lr\(|slr|lalr|first\s+and\s+follow|first\s+&\s+follow",
        "Lexical analysis": r"lexical|token|regular\s+expression|finite\s+automat",
        "Syntax-directed translation": r"syntax[\s-]directed|attribute|annotated",
        "Intermediate code and optimisation": r"intermediate\s+code|three[\s-]address|optimi[sz]|dag\b|basic\s+block",
        "Code generation and runtime": r"code\s+generation|activation\s+record|symbol\s+table|runtime",
    },
    "Operating Systems": {
        "Process scheduling": r"schedul|round\s+robin|fcfs|sjf|gantt",
        "Synchronisation (semaphores, mutual exclusion)": r"semaphore|mutual\s+exclusion|critical\s+section|wait.*signal|monitor",
        "Deadlocks": r"deadlock|banker",
        "Memory management (paging, segmentation)": r"paging|page\s+replacement|segmentation|virtual\s+memory|fragmentation",
        "File systems and I/O": r"file\s+system|disk\s+schedul|spool",
        "OS structure and types": r"operating\s+system\s+(?:can\s+be|design|structure)|distributed\s+system|kernel|microkernel",
    },
}


def topic_patterns(subject: str):
    return [(label, re.compile(rx, re.I)) for label, rx in TOPICS.get(subject, {}).items()]


def is_curated(subject: str) -> bool:
    return subject in TOPICS
