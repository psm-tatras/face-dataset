"""
FACET — LLM annotator prompts (prototype, CS papers).

Source of truth for definitions: docs/aspect-definitions.md (v0.1).

Annotation runs in three stages, so that no single generation grades
several aspects at once (avoids the halo effect seen in the pilot):

  Stage A  extract   — once per paper (each M and each R):
                       is each aspect stated in the abstract? quote the span.
  Stage B  relation  — once per (M, R) pair:
                       single primary relation (+ primary aspect when the
                       relation is COMPETES) + aspect-free overall grade.
  Stage C  aspect    — once per (M, R, aspect), only if the aspect is present
                       in BOTH abstracts (otherwise the grade is N/A and no
                       call is made): grade E/H/M/L/N with quoted evidence.
                       The model may answer N/A if Stage A extracted the
                       aspect wrongly; the pipeline stores N/A and logs it.

This file builds prompt strings and provides small pure helpers for checking
model output (grade parsing, verbatim-span checks). It makes no model calls.
The prompts contain no worked examples (zero-shot).
"""

import re
from string import Template

PROMPT_VERSION = "v0.1"

ASPECTS = ["TASK", "METHOD", "RESULT", "POSITIONING"]
# N/A is not a grade: the pipeline assigns it when Stage A finds the aspect
# missing, and Stage C may return it to correct Stage A (see is_na()).
GRADES = ["E", "H", "M", "L", "N"]
GRADE_VALUES = {"N": 0, "L": 1, "M": 2, "H": 3, "E": 4}

_GRADE_RE = re.compile(r"^\s*([EHMLN])\s*([+\-−]?)\s*$")


def is_na(grade: str) -> bool:
    """True if the model returned N/A (allowed in Stage C only)."""
    return (grade or "").strip().upper() in ("N/A", "NA")


def parse_grade(grade: str) -> tuple[str, str]:
    """Split a model grade such as "H-" into (base, modifier).

    The modifier is "+", "-" or "" (a Unicode minus is normalised to "-").
    Raises ValueError for anything that is not a valid E/H/M/L/N grade;
    check is_na() first for Stage C output.
    Use GRADE_VALUES[base] for the numeric value; the modifier only records
    the annotator's hesitation and does not change the value.
    """
    m = _GRADE_RE.match(grade or "")
    if not m:
        raise ValueError(f"invalid grade: {grade!r}")
    base, mod = m.groups()
    return base, "-" if mod == "−" else mod


_QUOTE_MAP = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'",
                            "\u2019": "'", "\u2032": "'", "\u2033": '"'})
_ELLIPSIS_RE = re.compile(r"\s*(?:\u2026|\.\.\.)\s*")
# Each piece of a span elided with "..." must have at least this many words,
# so that fragments like "We ... a" cannot pass on almost any abstract.
MIN_ELIDED_PIECE_WORDS = 3


def _normalise(text: str) -> str:
    """Lower-case, straight quotes, single spaces."""
    return " ".join(text.translate(_QUOTE_MAP).lower().split())


def span_in_text(span: str, text: str) -> bool:
    """True if `span` occurs in `text`, ignoring case, whitespace and
    curly vs straight quotes. A span elided with "..." or "\u2026" passes if
    every non-empty piece occurs in `text`, in order, and each piece has at
    least MIN_ELIDED_PIECE_WORDS words. Quote marks the model wraps around
    the whole span are ignored. An empty span never passes.

    Use this to verify every quoted span the model returns against the
    abstract it claims to quote.
    """
    s = _normalise(span).strip('"\'')
    t = _normalise(text)
    if not any(c.isalnum() for c in s):  # empty, or only "..." / punctuation
        return False
    if s in t:  # exact match, including abstracts that contain "..."
        return True
    pieces = [x.strip() for x in _ELLIPSIS_RE.split(s) if x.strip()]
    if len(pieces) < 2:
        return False
    if any(len(p.split()) < MIN_ELIDED_PIECE_WORDS for p in pieces):
        return False
    pos = 0
    for piece in pieces:
        idx = t.find(piece, pos)
        if idx < 0:
            return False
        pos = idx + len(piece)
    return True


def unverified_spans(spans: list[str], text: str) -> list[str]:
    """Return the spans that fail span_in_text() against `text`."""
    return [s for s in spans if not span_in_text(s, text)]

# ---------------------------------------------------------------------------
# Shared text blocks
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert annotator of scientific papers in computer science.
You judge how a cited paper (R) relates to a citing paper (M).

Rules you always follow:
1. Use ONLY the titles and abstracts given. Do not use anything you know about
   these papers from elsewhere (full text, authors, later impact). If you notice
   that outside knowledge influenced you, say so in "outside_knowledge".
2. Shared words are not evidence. Two abstracts both using a term such as
   "attention", "alignment" or "community" does not establish a link. A link
   must concern what the papers do, address, or find.
3. Every claim you make must be backed by a short span quoted verbatim from
   the abstracts.
4. High grades are rare. Most cited papers are general background.
5. Reply with a single JSON object and nothing else.
"""

GRADE_SCALE = """\
Grade scale:
  E (Essential) — M directly depends on R for this aspect: uses, extends,
                  replaces, or adopts it. Rare.
  H (High)      — R is directly comparable to M on this aspect, or R explicitly
                  states/addresses the same specific point.
  M (Medium)    — an indirect but real link: related variant, same sub-problem
                  from another angle, complementary finding.
  L (Low)       — same broad area only; the connection is generic.
  N (None)      — both abstracts state this aspect, but they are unrelated.
You may add "+" or "-" to a grade (e.g. "H-") if you hesitate between two
adjacent levels.
Where an aspect's own grade criteria differ from this general scale, the
aspect criteria take precedence.
"""

ASPECT_DEFS = {
    "TASK": {
        "what": "The specific problem the paper sets out to solve "
                "(input -> output, setting, constraints). Not the research area.",
        "present_if": "The abstract states what problem is addressed.",
        "criteria": """\
  E — M explicitly takes on R's problem formulation (e.g. "we address the task
      introduced in R"). Rare from abstracts.
  H — Same specific problem and setting.
  M — Same problem in a different setting, or a sub-/super-problem.
  L — Same research area, different problem.
  N — Different problem altogether.""",
        "rules": """\
  - Same area is not same task. "Both are NLP" is L at most.
  - Properties of a solution (fast, scalable, online) are not TASK unless M
    states them as the problem itself; they belong to METHOD or RESULT.""",
    },
    "METHOD": {
        "what": "How the paper solves the problem: model, algorithm, mechanism, "
                "training setup, analysis technique. Datasets, benchmarks and "
                "evaluation resources are also METHOD, with sublabel DATA.",
        "present_if": "The abstract describes the technique or resource used, "
                      "at least at the level of its mechanism.",
        "criteria": """\
  E — M uses, extends, or replaces R's method; or M evaluates on R's
      dataset/benchmark (sublabel DATA).
  H — R proposes a directly competing mechanism for the same purpose, or an
      analogous mechanism that plays the same role in M's approach even
      though R applies it to a different task (same idea, different
      realisation).
  M — Related technique family, or a similar mechanism that plays a different
      role than in M.
  L — Generic shared building block (e.g. both use RNNs, both use an optimiser).
  N — Unrelated techniques.""",
        "rules": """\
  - Ubiquitous tools (optimisers, dropout, a generic encoder-decoder) are L or N
    unless M's abstract names them as central.
  - If M's abstract does not name the dataset it uses, R's dataset cannot be
    graded E from the abstract alone.
  - Set "sublabel" to "DATA" when the link is a dataset/benchmark/resource,
    otherwise null.""",
    },
    "RESULT": {
        "what": "What the paper reports finding: performance claims, comparisons, "
                "empirical or theoretical results.",
        "present_if": "The abstract reports an outcome (numbers, comparisons, "
                      "qualitative findings, proofs).",
        "criteria": """\
  E — M's result is defined relative to R's result (M reproduces, refutes, or
      explicitly beats R's reported result).
  H — R reports results on the same benchmark/metric as M, so the outcomes are
      directly comparable.
  M — Comparable outcome on a related benchmark, or a finding that complements
      M's.
  L — Results in the same area, not comparable.
  N — Unrelated findings.""",
        "rules": """\
  - Complementary results score at most M.
  - A survey or comparison paper can be M if it reports which methods perform
    best on the same kind of data M evaluates on.""",
    },
    "POSITIONING": {
        "what": "Why the paper is needed: the limitation, gap, or open problem it "
                "states, and what it positions itself against.",
        "present_if": "The abstract states a limitation of existing work, a gap, "
                      "or a motivation. A plain description of the contribution "
                      "is not enough.",
        "criteria": """\
  E — R's abstract states the exact limitation M is built to fix, and M's
      framing follows it. Rare.
  H — R's abstract explicitly states or demonstrates the same specific
      limitation, or explicitly addresses the same gap.
  M — R exhibits the limitation without stating it (R is the kind of approach
      M criticises), or R states a related but different limitation.
  L — R mentions a generic difficulty of the area.
  N — No bearing on M's motivation.""",
        "rules": """\
  - Being the target of M's criticism is normally captured by METHOD
    (REPLACES / COMPETES). That alone gives POSITIONING M at most; H needs R's
    own abstract to state the limitation.""",
    },
}

# name -> (description, aspects it points to, grade cap on those aspects or None)
# COMPETES points to TASK or METHOD: Stage B picks one as "primary_aspect".
# BACKGROUND points to no aspect: every aspect is at most L by default (its
# cap below), and at most BACKGROUND_HARD_CAP with a separate quoted span.
# Evidence for H/E means the primary relation was wrong: Stage C then sets
# "relation_doubt" (as it does whenever a relation rule holds a grade down),
# and the pipeline flags the pair for review.
BACKGROUND_HARD_CAP = "M"

RELATIONS = {
    "USES": ("M uses R's method, tool or data", ("METHOD",), None),
    "EXTENDS": ("M builds on and extends R", ("METHOD",), None),
    "REPLACES": ("M proposes an alternative to R's approach", ("METHOD",), None),
    "COMPETES": ("R solves the same task differently", ("TASK", "METHOD"), None),
    "ANALOGOUS": ("R has an analogous mechanism for a different task", ("METHOD",), None),
    "COMPARES": ("R's results are directly comparable to M's", ("RESULT",), None),
    "MOTIVATES": ("R states the gap or limitation M addresses", ("POSITIONING",), None),
    "COMPLEMENTS": ("R's findings complement M's", ("RESULT",), "M"),
    "BACKGROUND": ("General context only", (), "L"),  # default L; hard cap below
}


def _relation_target(name: str) -> str:
    _, aspects, cap = RELATIONS[name]
    if not aspects:
        return (f"no aspect; every aspect at most {cap} by default, "
                f"{BACKGROUND_HARD_CAP} with separate evidence")
    target = " or ".join(aspects)
    if len(aspects) > 1:
        target += "; pick the stronger one as primary aspect"
    if cap:
        target += f", at most {cap}"
    return target


def _relations_table() -> str:
    return "\n".join(
        f"  {name:<12} — {desc} (points to: {_relation_target(name)})"
        for name, (desc, _, _) in RELATIONS.items()
    )


def _paper_block(label: str, title: str, abstract: str) -> str:
    return f"[{label}]\nTitle: {title.strip()}\nAbstract: {abstract.strip()}\n"


# ---------------------------------------------------------------------------
# Stage A — aspect extraction (one call per paper)
# ---------------------------------------------------------------------------

_EXTRACT_TEMPLATE = Template("""\
Read the abstract below and decide, for each aspect, whether the abstract
states it. If it does, quote the shortest span(s) that state it, verbatim.
Do not paraphrase and do not infer aspects the abstract does not state.

Aspects:
$aspect_list

$paper
Reply with JSON exactly in this form:
{
  "TASK":        {"present": true|false, "spans": ["..."]},
  "METHOD":      {"present": true|false, "spans": ["..."], "sublabel_data_spans": ["..."]},
  "RESULT":      {"present": true|false, "spans": ["..."]},
  "POSITIONING": {"present": true|false, "spans": ["..."]}
}
"sublabel_data_spans" lists spans naming datasets, benchmarks or resources
(empty list if none). Use an empty "spans" list when "present" is false.
""")


def build_extract_prompt(title: str, abstract: str) -> str:
    aspect_list = "\n".join(
        f"  {a}: {d['what']}\n      Present if: {d['present_if']}"
        for a, d in ASPECT_DEFS.items()
    )
    return _EXTRACT_TEMPLATE.substitute(
        aspect_list=aspect_list,
        paper=_paper_block("PAPER", title, abstract),
    )


# ---------------------------------------------------------------------------
# Stage B — primary relation + overall relevance (one call per pair)
# ---------------------------------------------------------------------------

_RELATION_TEMPLATE = Template("""\
M is the citing paper. R is a paper that M cites.

Step 1. Choose the SINGLE primary relation of R to M, i.e. the strongest way
R bears on M that the abstracts support. Choose exactly one:
$relations
If you choose COMPETES, also choose the primary aspect: TASK if the stronger
link is that R solves the same specific problem, METHOD if it is that R uses
a directly competing mechanism. For every other relation, primary aspect is
null.

Step 2. Give an overall relevance grade for how important R is to M, ignoring
any division into aspects. This is a holistic judgement, not an average.
$grade_scale
$m_block
$r_block
Reply with JSON exactly in this form:
{
  "primary_relation": "<one of: $relation_names>",
  "primary_aspect": "TASK" | "METHOD" | null,
  "relation_evidence": {"M": "<quoted span>", "R": "<quoted span>"},
  "overall": "<E|H|M|L|N, optional +/->",
  "confidence": "sure|unsure",
  "outside_knowledge": true|false
}
If the relation is BACKGROUND, relation evidence spans may be empty.
""")


def build_relation_prompt(m_title: str, m_abstract: str,
                          r_title: str, r_abstract: str) -> str:
    return _RELATION_TEMPLATE.substitute(
        relations=_relations_table(),
        grade_scale=GRADE_SCALE,
        m_block=_paper_block("M — citing paper", m_title, m_abstract),
        r_block=_paper_block("R — cited paper", r_title, r_abstract),
        relation_names="|".join(RELATIONS),
    )


# ---------------------------------------------------------------------------
# Stage C — one aspect grade (one call per pair per aspect)
# ---------------------------------------------------------------------------

_ASPECT_TEMPLATE = Template("""\
M is the citing paper. R is a paper that M cites.
Grade ONE aspect only: $aspect.
Question: how does R bear on M's $aspect? This is directional — judge what R
contributes to M's $aspect, not how similar the two abstracts are overall.
Ignore every other aspect.

Definition of $aspect: $what

Grade criteria for $aspect:
$criteria

Boundary rules:
$rules

$grade_scale
Primary relation already assigned to this pair: $relation
($relation_desc; it points to: $relation_aspect.)
$relation_rule

$m_block
M's $aspect, as stated in its abstract: $m_spans

$r_block
R's $aspect, as stated in its abstract: $r_spans

Reply with JSON exactly in this form:
{
  "aspect": "$aspect",
  "grade": "<E|H|M|L|N, optional +/-, or N/A>",
  "sublabel": $sublabel_field,
  "evidence": {"M": "<quoted span>", "R": "<quoted span>"},
  "reason": "<one sentence>",
  "confidence": "sure|unsure",
  "outside_knowledge": true|false,
  "relation_doubt": true|false
}
Evidence spans are required for grades M and above.
Set "relation_doubt" to true if the abstracts support a higher grade on
$aspect than the primary relation's rule above allows, i.e. the assigned
relation looks wrong. Still give the grade the rule allows; do not exceed it.
Explain the doubt in "reason". Otherwise set it to false.
Use "N/A" only if, on reading the full abstracts, M or R does not actually
state $aspect (the quoted spans above were extracted wrongly). Then say which
paper lacks it in "reason". Do not use N/A for a weak link; use L or N.
""")


_OTHER_ASPECT_RULE = (
    "This relation does not point to {aspect}. You may give H or E only if "
    "you can quote a separate span from R's abstract that supports it on "
    "{aspect} by itself. Otherwise the grade is at most M."
)


def _relation_rule(aspect: str, primary_relation: str,
                   primary_aspect: str | None) -> tuple[str, str]:
    """Return (what the relation points to, grading rule for this aspect)."""
    _, aspects, cap = RELATIONS[primary_relation]
    if primary_relation == "COMPETES":
        aspects = (primary_aspect,)
    if not aspects:
        target = "no aspect"
        rule = (f"This relation points to no aspect, so {aspect} is at most "
                f"{cap} by default. You may give {BACKGROUND_HARD_CAP} only if "
                f"you can quote a separate span from R's abstract that "
                f"supports it on {aspect} by itself. Never give more than "
                f"{BACKGROUND_HARD_CAP} for this relation; if the abstracts "
                f"support H or E, give {BACKGROUND_HARD_CAP} and set "
                f"\"relation_doubt\" to true.")
    elif aspect in aspects:
        target = aspect
        if cap:
            rule = (f"This relation points to {aspect}, but caps it: the "
                    f"grade on {aspect} is at most {cap}.")
        else:
            rule = (f"This relation points to {aspect}; it may receive the "
                    f"grade its criteria support without further evidence "
                    f"beyond the quoted spans.")
    else:
        target = " or ".join(aspects)
        rule = _OTHER_ASPECT_RULE.format(aspect=aspect)
    return target, rule


def build_aspect_prompt(aspect: str,
                        m_title: str, m_abstract: str, m_spans: list[str],
                        r_title: str, r_abstract: str, r_spans: list[str],
                        primary_relation: str,
                        primary_aspect: str | None = None) -> str:
    """Call only when the aspect is present in both M and R (from Stage A).

    `primary_aspect` comes from Stage B and is required ("TASK" or "METHOD")
    when `primary_relation` is COMPETES; it is ignored otherwise.
    """
    if aspect not in ASPECT_DEFS:
        raise ValueError(f"unknown aspect: {aspect}")
    if primary_relation not in RELATIONS:
        raise ValueError(f"unknown relation: {primary_relation}")
    if primary_relation == "COMPETES" and primary_aspect not in ("TASK", "METHOD"):
        raise ValueError("COMPETES needs primary_aspect 'TASK' or 'METHOD', "
                         f"got {primary_aspect!r}")
    d = ASPECT_DEFS[aspect]
    rel_desc = RELATIONS[primary_relation][0]
    rel_aspect, rel_rule = _relation_rule(aspect, primary_relation, primary_aspect)
    return _ASPECT_TEMPLATE.substitute(
        aspect=aspect,
        what=d["what"],
        criteria=d["criteria"],
        rules=d["rules"],
        grade_scale=GRADE_SCALE,
        relation=primary_relation,
        relation_desc=rel_desc,
        relation_aspect=rel_aspect,
        relation_rule=rel_rule,
        m_block=_paper_block("M — citing paper", m_title, m_abstract),
        m_spans=" | ".join(f'"{s}"' for s in m_spans),
        r_block=_paper_block("R — cited paper", r_title, r_abstract),
        r_spans=" | ".join(f'"{s}"' for s in r_spans),
        sublabel_field='"DATA" or null' if aspect == "METHOD" else "null",
    )