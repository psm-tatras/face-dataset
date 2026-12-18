"""
FACET — LLM annotator prompt (CS and physics papers). Simple version.

One call per (M, R) pair. The model reads both abstracts and grades every
aspect, or returns NA when the aspect is not stated in M's or R's abstract.

Output:
  {"TASK":        {"grade": "H",  "reason": "..."},
   "METHOD":      {"grade": "E",  "reason": "..."},
   "RESULT":      {"grade": "NA", "reason": "..."},
   "POSITIONING": {"grade": "L",  "reason": "..."},
   "OVERALL":     {"grade": "M",  "reason": "..."}}

Field-neutral definitions are shared. By default one mixed example set (CS and
physics) is used, so no field label is needed; build_messages(..., field="cs" |
"physics") selects a field-specific set if the field is known.

This file only builds the prompt and parses the reply. It makes no model calls.
"""

import json
import re
from string import Template

# v1.4.2: METHOD is NA (not L) when M's abstract only reviews or discusses and
#         names no technique (physics reviews were graded L on every reference).
# v1.4.3: same instructions and examples, now in the system message with only the
#         pair in the user message (and the reply format before the pair), so
#         OpenAI prompt caching reuses the shared part instead of re-writing it.
PROMPT_VERSION = "v1.4.3-fewshot"

ASPECTS = ["TASK", "METHOD", "RESULT", "POSITIONING"]
KEYS = ASPECTS + ["OVERALL"]          # OVERALL: aspect-free importance of R to M
GRADES = ["E", "H", "M", "L", "N", "NA"]
GRADE_VALUES = {"N": 0, "L": 1, "M": 2, "H": 3, "E": 4, "NA": None}

SYSTEM_PROMPT = """\
You are an expert annotator of scientific papers. You judge how a cited
paper (R) relates to a citing paper (M), using only their titles and abstracts.
Shared words are not evidence: a link must concern what the papers do, address
or find. Reply with a single JSON object and nothing else.
"""

# Shared part: instructions, worked examples and reply format. It goes in the
# system message and is identical for every pair of an example set, so OpenAI
# prompt caching can reuse it (the cache breakpoint sits at the end of a message).
_SHARED_TEMPLATE = Template("""\
M is the citing paper. R is a paper that M cites.
For each aspect, judge what R contributes to M on that aspect.

ASPECTS
  TASK        = the problem M solves or the question it studies (not the
                research area).
  METHOD      = how M does it: model, algorithm, mechanism, training setup,
                derivation or proof technique, calculational scheme,
                experimental or observational setup, instrument.
                Datasets, benchmarks and codes M uses also count as METHOD.
  RESULT      = what M reports: performance, measurements, computed
                quantities, theorems or bounds, comparisons, findings.
  POSITIONING = the limitation, gap or motivation M states.

FOR EACH ASPECT, FOLLOW THESE STEPS IN ORDER
  Step 1. Does M's abstract mention this aspect? Does R's abstract mention it?
          If either one does not mention it at all, the grade is NA. Stop.
          NA means MISSING, not unrelated. Every abstract states a TASK, so
          TASK is almost never NA.
          METHOD is mentioned only if the abstract names a specific
          technique, model, calculation or setup. If M's abstract only says
          it reviews, surveys or discusses models, results or corrections,
          without saying how they are obtained, METHOD is NA, not L. If M
          reviews one specific method and describes it, that is M's METHOD.
  Step 2. Both mention it. Are they related?
          Not related at all                         -> N
          Same broad area, or a generic tool only    -> L
          (e.g. both use CNNs or an optimiser; both do one-loop
          calculations or use a standard numerical package)
  Step 3. There is a specific link. Choose the highest grade that fits:
          E = M builds on R: M uses, extends, modifies or replaces R's method;
              M evaluates on a dataset that R INTRODUCES; M's result confirms,
              corrects or contradicts R's result; R states the exact gap that
              M fixes. Both papers merely using the same dataset or benchmark
              is never E.
              E needs words in M's ABSTRACT that refer to R's method or
              result, name R's dataset, or state R's gap. "M could use R", "R is useful for M"
              or "R is related to M" is never E. Without such words: at most H.
          H = R is a direct counterpart: same specific problem; competing or
              very similar mechanism; results on the same benchmark (H on
              RESULT, not E); R states the same limitation.
          M = a real but indirect link: related technique, sub-problem,
              related finding or limitation.

RULES
  - Use only the two abstracts. Shared words are not evidence: technical
    terms ("attention", "one-loop", "amplitude") recur across a whole field.
  - Grade each aspect on its own. One link belongs to one aspect; do not
    raise the other aspects because of it.
  - Most cited papers are L or N on most aspects. In a typical reference
    list only one or two papers deserve E on any aspect, and only a few H.
  - OVERALL = how important R is to M as a whole (never NA).
  - Write the reason first, then the grade. Reason: one sentence, at most
    20 words, naming the link or the lack of one.

$examples
REPLY FORMAT
For the pair in the next message, reply with JSON exactly in this form:
{
  "TASK":        {"reason": "...", "grade": "E|H|M|L|N|NA"},
  "METHOD":      {"reason": "...", "grade": "E|H|M|L|N|NA"},
  "RESULT":      {"reason": "...", "grade": "E|H|M|L|N|NA"},
  "POSITIONING": {"reason": "...", "grade": "E|H|M|L|N|NA"},
  "OVERALL":     {"reason": "...", "grade": "E|H|M|L|N"}
}
""")

# Per-pair part: the user message.
_PAIR_TEMPLATE = Template("""\
NOW GRADE THIS PAIR

$m_block
$r_block
Reply with the JSON object only.
""")


def _paper_block(label: str, title: str, abstract: str) -> str:
    return f"[{label}]\nTitle: {title.strip()}\nAbstract: {abstract.strip()}\n"


# ---------------------------------------------------------------------------
# Worked examples (few-shot)
#
# Taken from two citing papers that must NOT appear in the dataset or in any
# evaluation: 1703.08885 (QA from unstructured text) and 1705.08091 (local
# monotonic attention). Grades are hand-set anchors; review before use.
# Grade mix across the 5 examples: E1 H6 M3 L4 N5 NA1 (plus OVERALL).
# ---------------------------------------------------------------------------

_EX_M1 = ("Question Answering from Unstructured Text by Retrieval and Comprehension",
    "Open domain Question Answering (QA) systems must interact with external "
    "knowledge sources, such as web pages, to find relevant information. "
    "Information sources like Wikipedia, however, are not well structured and "
    "difficult to utilize in comparison with Knowledge Bases (KBs). In this work "
    "we present a two-step approach to question answering from unstructured "
    "text, consisting of a retrieval step and a comprehension step. For "
    "comprehension, we present an RNN based attention model with a novel "
    "mixture mechanism for selecting answers from either retrieved articles or "
    "a fixed vocabulary. For retrieval we introduce a hand-crafted model and a "
    "neural model for ranking relevant articles. We achieve state-of-the-art "
    "performance on WikiMovies dataset, reducing the error by 40%. Our "
    "experimental results further demonstrate the importance of each of the "
    "introduced components.")

_EX_M2 = ("Local Monotonic Attention Mechanism for End-to-End Speech and Language Processing",
    "Recently, encoder-decoder neural networks have shown impressive performance "
    "on many sequence-related tasks. The architecture commonly uses an "
    "attentional mechanism which allows the model to learn alignments between "
    "the source and the target sequence. Most attentional mechanisms used today "
    "is based on a global attention property which requires a computation of a "
    "weighted summarization of the whole input sequence generated by encoder "
    "states. However, it is computationally expensive and often produces "
    "misalignment on the longer input sequence. Furthermore, it does not fit "
    "with monotonous or left-to-right nature in several tasks, such as automatic "
    "speech recognition (ASR), grapheme-to-phoneme (G2P), etc. In this paper, we "
    "propose a novel attention mechanism that has local and monotonic "
    "properties. Various ways to control those properties are also explored. "
    "Experimental results on ASR, G2P and machine translation between two "
    "languages with similar sentence structures, demonstrate that the proposed "
    "encoder-decoder model with local monotonic attention could achieve "
    "significant performance improvements and reduce the computational "
    "complexity in comparison with the one that used the standard global "
    "attention architecture.")

# (label, M, R title, R abstract, answer)
_EXAMPLES = [
    ("Core reference: R introduces the dataset M names, and states M's gap",
     _EX_M1,
     "Key-Value Memory Networks for Directly Reading Documents",
     "Directly reading documents and being able to answer questions from them is "
     "an unsolved challenge. To avoid its inherent difficulty, question answering "
     "(QA) has been directed towards using Knowledge Bases (KBs) instead, which has "
     "proven effective. Unfortunately KBs often suffer from being too restrictive, "
     "as the schema cannot support certain types of answers, and too sparse, e.g. "
     "Wikipedia contains much more information than Freebase. In this work we "
     "introduce a new method, Key-Value Memory Networks, that makes reading "
     "documents more viable by utilizing different encodings in the addressing and "
     "output stages of the memory read operation. To compare using KBs, information "
     "extraction or Wikipedia documents directly in a single framework we construct "
     "an analysis tool, WikiMovies, a QA dataset that contains raw text alongside a "
     "preprocessed KB, in the domain of movies. Our method reduces the gap between "
     "all three settings. It also achieves state-of-the-art results on the existing "
     "WikiQA benchmark.",
     {"TASK": ("Both answer questions by reading documents such as Wikipedia instead of a knowledge base.", "H"),
      "METHOD": ("M evaluates on WikiMovies, the dataset R introduces, and M's abstract names it.", "E"),
      "RESULT": ("Both report results on WikiMovies, so the outcomes are directly comparable.", "H"),
      "POSITIONING": ("R states M's gap: knowledge bases are restrictive and reading documents directly is hard.", "H"),
      "OVERALL": ("R introduced M's benchmark and states the problem M addresses.", "E")}),

    ("Topically distant, but an analogous mechanism: high on METHOD only",
     _EX_M1,
     "Pointer Sentinel Mixture Models",
     "Recent neural network sequence models with softmax classifiers have achieved "
     "their best language modeling performance only with very large hidden states "
     "and large vocabularies. Even then they struggle to predict rare or unseen "
     "words even if the context makes the prediction unambiguous. We introduce the "
     "pointer sentinel mixture architecture for neural sequence models which has "
     "the ability to either reproduce a word from the recent context or produce a "
     "word from a standard softmax classifier. Our pointer sentinel-LSTM model "
     "achieves state of the art language modeling performance on the Penn Treebank "
     "(70.9 perplexity) while using far fewer parameters than a standard softmax "
     "LSTM. In order to evaluate how well language models can exploit longer "
     "contexts and deal with more realistic vocabularies and larger corpora we also "
     "introduce the freely available WikiText corpus.",
     {"TASK": ("R does language modelling, M does question answering; only the broad NLP area is shared.", "L"),
      "METHOD": ("R mixes copying from context with a vocabulary softmax, the same role as M's answer mixture.", "H"),
      "RESULT": ("R reports Penn Treebank perplexity; M reports QA accuracy on WikiMovies.", "N"),
      "POSITIONING": ("R targets rare words in softmax models; M targets unstructured text versus knowledge bases.", "N"),
      "OVERALL": ("An analogous mechanism for M's answer selection, from a different task.", "M")}),

    ("Topically close, but only background: low despite shared words",
     _EX_M1,
     "SQuAD: 100,000+ Questions for Machine Comprehension of Text",
     "We present the Stanford Question Answering Dataset (SQuAD), a new reading "
     "comprehension dataset consisting of 100,000+ questions posed by crowdworkers "
     "on a set of Wikipedia articles, where the answer to each question is a "
     "segment of text from the corresponding reading passage. We analyze the "
     "dataset to understand the types of reasoning required to answer the "
     "questions, leaning heavily on dependency and constituency trees. We build a "
     "strong logistic regression model, which achieves an F1 score of 51.0%, a "
     "significant improvement over a simple baseline (20%). However, human "
     "performance (86.8%) is much higher, indicating that the dataset presents a "
     "good challenge problem for future research.",
     {"TASK": ("R's passage reading comprehension is M's comprehension step, without retrieval.", "M"),
      "METHOD": ("R offers a dataset and a logistic regression baseline that M's abstract never mentions.", "L"),
      "RESULT": ("Both report QA accuracy, but on different datasets.", "L"),
      "POSITIONING": ("R motivates a harder comprehension benchmark; M's gap is unstructured sources versus KBs.", "N"),
      "OVERALL": ("A related QA dataset that M's abstract neither uses nor compares against.", "L")}),

    ("Generic tool: L or N, and NA where R states no gap",
     _EX_M1,
     "Adam: A Method for Stochastic Optimization",
     "We introduce Adam, an algorithm for first-order gradient-based optimization "
     "of stochastic objective functions, based on adaptive estimates of lower-order "
     "moments. The method is straightforward to implement, is computationally "
     "efficient, has little memory requirements, is invariant to diagonal "
     "rescaling of the gradients, and is well suited for problems that are large "
     "in terms of data and/or parameters. The method is also appropriate for "
     "non-stationary objectives and problems with very noisy and/or sparse "
     "gradients. The hyper-parameters have intuitive interpretations and typically "
     "require little tuning. Empirical results demonstrate that Adam works well in "
     "practice and compares favorably to other stochastic optimization methods.",
     {"TASK": ("R solves stochastic optimization; M solves question answering.", "N"),
      "METHOD": ("Adam is a generic optimiser that M's abstract does not mention.", "L"),
      "RESULT": ("R reports optimiser performance; M reports QA accuracy.", "N"),
      "POSITIONING": ("R's abstract states no limitation or gap, so this aspect is missing.", "NA"),
      "OVERALL": ("A general training tool, not specific to M's problem.", "L")}),

    ("Competing fix for the same limitation: H, not E",
     _EX_M2,
     "Joint CTC-Attention based End-to-End Speech Recognition using Multi-task Learning",
     "Recently, there has been an increasing interest in end-to-end speech "
     "recognition that directly transcribes speech to text without any predefined "
     "alignments. One approach is the attention-based encoder-decoder framework "
     "that learns a mapping between variable-length input and output sequences in "
     "one step using a purely data-driven method. The attention model has often "
     "been shown to improve the performance over another end-to-end approach, the "
     "Connectionist Temporal Classification (CTC), mainly because it explicitly "
     "uses the history of the target character without any conditional "
     "independence assumptions. However, we observed that the performance of the "
     "attention has shown poor results in noisy condition and is hard to learn in "
     "the initial training stage with long input sequences. This is because the "
     "attention model is too flexible to predict proper alignments in such cases "
     "due to the lack of left-to-right constraints as used in CTC. This paper "
     "presents a novel method for end-to-end speech recognition to improve "
     "robustness and achieve fast convergence by using a joint CTC-attention model "
     "within the multi-task learning framework, thereby mitigating the alignment "
     "issue. An experiment on the WSJ and CHiME-4 tasks demonstrates its "
     "advantages over both the CTC and attention-based encoder-decoder baselines, "
     "showing 5.4-14.6% relative improvements in Character Error Rate (CER).",
     {"TASK": ("R targets end-to-end speech recognition, one of several monotonic tasks M addresses.", "M"),
      "METHOD": ("R fixes attention misalignment with joint CTC training, a competing fix to M's monotonic attention.", "H"),
      "RESULT": ("Both report speech recognition gains, but M's abstract names no shared benchmark.", "M"),
      "POSITIONING": ("R states M's limitation: attention lacks left-to-right constraints and misaligns long inputs.", "H"),
      "OVERALL": ("A direct competitor addressing the same attention alignment problem.", "H")}),
]


# --- Physics examples (hep-ph) ---------------------------------------------
# Citing papers 0709.2332 and 0802.0313; exclude them from the dataset.
# Neither M abstract states a gap, so POSITIONING is NA in all of them; the
# physics set therefore also carries the CS joint-CTC example, which shows a
# POSITIONING grade.

_EX_P1 = ("A new method for the numerical evaluation of one-loop amplitudes",
    "We recently presented a new method for the evaluation of one-loop amplitude "
    "of arbitrary scattering processes, in which the reduction to scalar "
    "integrals is performed at the integrand level. In this talk, we review the "
    "main features of the method and briefly summarize the results of the first "
    "calculations performed using it.")

_EX_P2 = ("Comments on \"Gauge Fields and Unparticles\"",
    "The derivation of Feynman rules for unparticles carrying standard model "
    "quantum numbers is discussed. In particular, this note demonstrates that an "
    "application of Mandelstam's approach to constructing a gauge-invariant "
    "action reproduces for unparticles the vertices one obtains through the "
    "usual minimal coupling scheme; other non-trivial requirements are satisfied "
    "as well. This approach is compared to an alternative method 0801.0892 that "
    "has recently been constructed by A. L. Licht.")

_PHYSICS_EXAMPLES = [
    ("M reviews the method R introduced: METHOD E; NA where an abstract lacks the aspect",
     _EX_P1,
     "Reducing full one-loop amplitudes to scalar integrals at the integrand level",
     "We show how to extract the coefficients of the 4-, 3-, 2- and 1-point "
     "one-loop scalar integrals from the full one-loop amplitude of arbitrary "
     "scattering processes. In a similar fashion, also the rational terms can be "
     "derived. Basically no information on the analytical structure of the "
     "amplitude is required, making our method appealing for an efficient "
     "numerical implementation",
     {"TASK": ("Both evaluate one-loop amplitudes of arbitrary scattering processes via scalar integrals.", "H"),
      "METHOD": ("M's abstract describes R's method: reduction to scalar integrals at the integrand level.", "E"),
      "RESULT": ("R's abstract reports no outcome, only the method, so this aspect is missing.", "NA"),
      "POSITIONING": ("M's abstract states no limitation or gap.", "NA"),
      "OVERALL": ("R presents the method that M reviews.", "E")}),

    ("Competing technique for part of M's problem: H, not E",
     _EX_P1,
     "Reduction of one-loop tensor 5-point integrals",
     "A new method for the reduction of one-loop tensor 5-point integrals to "
     "related 4-point integrals is proposed. In contrast to the usual "
     "Passarino-Veltman reduction and other methods used in the literature, this "
     "reduction avoids the occurrence of inverse Gram determinants, which "
     "potentially cause severe numerical instabilities in practical calculations. "
     "Explicit results for the 5-point tensor coefficients are presented up to "
     "rank 4. The expressions for the reduction of the relevant 1-, 2-, 3-, and "
     "4-point tensor coefficients to scalar integrals are also included; apart "
     "from these standard integrals no other integrals are needed.",
     {"TASK": ("R reduces 5-point tensor integrals, one sub-problem of M's one-loop amplitude evaluation.", "M"),
      "METHOD": ("R offers a competing reduction scheme, not M's integrand-level method.", "H"),
      "RESULT": ("R gives tensor coefficient formulas; M summarizes first calculations; nothing shared.", "L"),
      "POSITIONING": ("M's abstract states no limitation or gap.", "NA"),
      "OVERALL": ("A competing reduction technique for part of M's problem.", "M")}),

    ("Same field, shared jargon, no specific link: L",
     _EX_P1,
     "The gamma gamma to gamma gamma process in the Standard and SUSY models at high energies",
     "We study the helicity amplitudes of the process gamma gamma -> gamma gamma "
     "at high energy, which in the standard and SUSY models first arise at the "
     "one-loop order. In the standard model (SM), the diagrams involve W and "
     "charged quark and lepton loops, while in SUSY we also have contributions "
     "from chargino, charged sfermion and Higgs loop diagrams. The SUSY "
     "contributions are most important in the region above the threshold for "
     "producing the supersymmetric partners; since there, they interfere most "
     "effectively with the primarily imaginary SM amplitudes. Simple expressions "
     "for the relevant 1-loop functions are given, which provide a direct "
     "overview of the behaviour of the helicity amplitudes in the whole parameter "
     "space at high energies. The various characteristics of a large set of "
     "observables are studied in detail.",
     {"TASK": ("R studies one process in SM and SUSY; M develops a general evaluation method.", "L"),
      "METHOD": ("R uses standard one-loop diagram calculations, not tied to M's integrand-level reduction.", "L"),
      "RESULT": ("Both report one-loop amplitude results, but M's abstract names no shared process.", "L"),
      "POSITIONING": ("M's abstract states no limitation or gap.", "NA"),
      "OVERALL": ("A one-loop calculation in the same area, with no stated link to M's method.", "L")}),

    ("M names R and contradicts its result: RESULT E",
     _EX_P2,
     "Gauge Fields and Unparticles",
     "We show that a rigorous path integral method of introducing gauge fields in "
     "the UnParticle lagrangian leads to somewhat different and more complicated "
     "vertexes than those currently used.",
     {"TASK": ("Both derive how gauge fields couple to unparticles, i.e. their Feynman rules.", "H"),
      "METHOD": ("M compares its gauge-invariant action approach with R's path-integral method, which M names.", "H"),
      "RESULT": ("M finds the usual minimal-coupling vertices, against R's different vertices; M names R.", "E"),
      "POSITIONING": ("M's abstract states no limitation or gap.", "NA"),
      "OVERALL": ("M is a direct comment on R and compares against it.", "E")}),

    ("Foundational concept: overall M while most aspects are low",
     _EX_P2,
     "Unparticle Physics",
     "I discuss some simple aspects of the low-energy physics of a nontrivial "
     "scale invariant sector of an effective field theory -- physics that cannot "
     "be described in terms of particles. I argue that it is important to take "
     "seriously the possibility that the unparticle stuff described by such a "
     "theory might actually exist in our world. I suggest a scenario in which "
     "some details of the production of unparticle stuff can be calculated. I "
     "find that in the appropriate low energy limit, unparticle stuff with scale "
     "dimension d_U looks like a non-integral number d_U of invisible particles. "
     "Thus dramatic evidence for a nontrivial scale invariant sector could show "
     "up experimentally in missing energy distributions.",
     {"TASK": ("R introduces unparticles; M studies one sub-problem, Feynman rules for charged unparticles.", "M"),
      "METHOD": ("R uses general effective field theory arguments; M uses Mandelstam's gauge-invariant action.", "L"),
      "RESULT": ("R predicts missing-energy signatures; M derives vertex functions.", "N"),
      "POSITIONING": ("M's abstract states no limitation or gap.", "NA"),
      "OVERALL": ("R introduces the concept M studies, but shares no specific method or result.", "M")}),
]

EXAMPLE_SETS = {
    # Default when the field is unknown: all 5 CS examples + 4 physics examples
    # (the physics "competing technique" one is left out; CS example 5 covers it).
    "mixed": _EXAMPLES + [_PHYSICS_EXAMPLES[i] for i in (0, 2, 3, 4)],
    "cs": _EXAMPLES,
    "physics": _PHYSICS_EXAMPLES + [_EXAMPLES[4]],   # + joint CTC: shows POSITIONING H
}


def _render_answer(ans: dict) -> str:
    lines = [f'  "{k}": {{"reason": {json.dumps(r)}, "grade": "{g}"}}'
             for k, (r, g) in ans.items()]
    return "{\n" + ",\n".join(lines) + "\n}"


def _render_examples(examples: list) -> str:
    parts = ["WORKED EXAMPLES",
             "These examples were chosen to show every grade, so they contain more",
             "high grades than a real reference list. Do not copy their grades;",
             "judge each new pair from its own abstracts.", ""]
    for i, (label, (mt, ma), rt, ra, ans) in enumerate(examples, 1):
        parts += [f"--- Example {i}: {label} ---",
                  _paper_block("M — citing paper", mt, ma),
                  _paper_block("R — cited paper", rt, ra),
                  "Answer:", _render_answer(ans), ""]
    return "\n".join(parts)


EXAMPLE_BLOCKS = {field: _render_examples(ex) for field, ex in EXAMPLE_SETS.items()}
FIELDS = tuple(EXAMPLE_SETS)

# Domain labels written by notebooks/qwen_domain_classification.ipynb -> example set.
# Fields with no examples of their own (maths, biology, finance, economics) and
# unknown / unclassified papers get "mixed".
DOMAIN_TO_FIELD = {
    "Computer Science": "cs",
    "Electrical Engineering and Systems Science": "cs",
    "Statistics": "cs",
    "Physics": "physics",
}


def field_for_domain(domain: str | None) -> str:
    """Example set for a paper's domain label; "mixed" when unknown."""
    return DOMAIN_TO_FIELD.get(domain or "", "mixed")
# Citing papers used in the examples: exclude them from the dataset.
EXAMPLE_M_IDS = {"1703.08885", "1705.08091", "0709.2332", "0802.0313"}


SYSTEM_MESSAGES = {field: SYSTEM_PROMPT + "\n" + _SHARED_TEMPLATE.substitute(examples=block)
                   for field, block in EXAMPLE_BLOCKS.items()}


def build_messages(m_title: str, m_abstract: str,
                   r_title: str, r_abstract: str, field: str = "mixed") -> list[dict]:
    """Chat messages for one pair: the shared system message of the example set
    (identical for every pair, so it can be cached) and a user message with the pair.
    field selects the worked examples: "mixed" (default), "cs" or "physics"."""
    if field not in SYSTEM_MESSAGES:
        raise ValueError(f"unknown field {field!r}; expected one of {FIELDS}")
    pair = _PAIR_TEMPLATE.substitute(
        m_block=_paper_block("M — citing paper", m_title, m_abstract),
        r_block=_paper_block("R — cited paper", r_title, r_abstract),
    )
    return [{"role": "system", "content": SYSTEM_MESSAGES[field]},
            {"role": "user", "content": pair}]


def cache_key(field: str = "mixed") -> str:
    """prompt_cache_key for requests sharing a system message."""
    return f"facet-{PROMPT_VERSION}-{field}"


def build_prompt(m_title: str, m_abstract: str,
                 r_title: str, r_abstract: str, field: str = "mixed") -> str:
    """The whole prompt as one text (shared part + pair), e.g. for notebooks.
    API calls should use build_messages, which keeps the shared part cacheable."""
    sys_msg, user = build_messages(m_title, m_abstract, r_title, r_abstract, field)
    return sys_msg["content"].removeprefix(SYSTEM_PROMPT + "\n") + "\n" + user["content"]


def _norm_grade(g) -> str:
    g = str(g or "").strip().upper().replace("/", "")   # "N/A" -> "NA"
    g = re.sub(r"[+\-−]$", "", g)                       # drop any +/- modifier
    return g


def parse_reply(text: str) -> dict:
    """Parse and validate a model reply.

    Returns {key: {"grade", "value", "reason"}} for every key in KEYS.
    Raises ValueError if the reply is not usable (re-ask the model then).
    """
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text or "", re.S)
        if not m:
            raise ValueError("no JSON object in reply")
        obj = json.loads(m.group(0))
    out = {}
    for k in KEYS:
        v = obj.get(k)
        if not isinstance(v, dict):
            raise ValueError(f"missing {k}")
        g = _norm_grade(v.get("grade"))
        if g not in GRADES or (k == "OVERALL" and g == "NA"):
            raise ValueError(f"invalid grade for {k}: {v.get('grade')!r}")
        out[k] = {"grade": g, "value": GRADE_VALUES[g],
                  "reason": str(v.get("reason", "")).strip()}
    return out

# ===========================================================================
# Aspect EXTRACTION (extractive): copy the spans of one abstract that state
# its TASK, METHOD, RESULT and POSITIONING. Same aspects and definitions as
# the grading prompt above, so extracted spans and grades mean the same thing.
# Layout as for grading: instructions + examples in the system message
# (cacheable), the paper alone in the user message.
# ===========================================================================

EXTRACT_PROMPT_VERSION = "x1.0-extractive"
EXTRACT_MAX_SPANS = 4                    # per aspect

EXTRACT_SYSTEM_PROMPT = """\
You are an expert annotator of scientific papers. You mark the parts of an
abstract that state the paper's task, method, result and positioning, by
copying them exactly. You never paraphrase. Reply with a single JSON object
and nothing else.
"""

_EXTRACT_TEMPLATE = Template("""\
Mark, in the ABSTRACT of one paper, the spans that state each aspect of that
paper. The title is context only: never copy spans from the title.

ASPECTS (the paper's own, not the work it cites or builds on)
  TASK        = the problem the paper solves or the question it studies (not
                the research area).
  METHOD      = how the paper does it: model, algorithm, mechanism, training
                setup, derivation or proof technique, calculational scheme,
                experimental or observational setup, instrument. Datasets,
                benchmarks and codes the paper uses also count as METHOD.
  RESULT      = what the paper reports: performance, measurements, computed
                quantities, theorems or bounds, comparisons, findings.
  POSITIONING = the limitation, gap or motivation the paper states, including
                shortcomings of earlier work that it addresses.

EXTRACTION RULES
  1. Copy, never write. Every span must be an exact, contiguous substring of
     the abstract: same words, spelling, case, symbols, LaTeX and
     punctuation, even if they contain typos. No ellipses ("..."), no
     joining of separate pieces, no added or changed words.
  2. Take the shortest stretch that still states the aspect on its own,
     usually a clause or a noun phrase; at most one sentence. Leave out
     openers such as "In this paper, we" or "Our results show that".
  3. Up to $max_spans spans per aspect, in the order they appear. Use several
     spans when the abstract states several distinct items (e.g. two
     components of a method, a dataset, two findings); do not split one
     statement into pieces.
  4. If the abstract does not state an aspect, give an empty list []. Do not
     stretch: background about the field is not the TASK; "we present
     results" or "results are discussed" states no RESULT; "we discuss" or
     "we review" without saying how names no METHOD.
  5. The same text may appear under two aspects only when it states both,
     e.g. "a new method for X" can be both METHOD and TASK.

$examples
REPLY FORMAT
For the paper in the next message, reply with JSON exactly in this form:
{
  "TASK":        ["span", ...],
  "METHOD":      ["span", ...],
  "RESULT":      ["span", ...],
  "POSITIONING": ["span", ...]
}
""")

_EXTRACT_PAPER_TEMPLATE = Template("""\
NOW MARK THIS PAPER

Title: $title
Abstract: $abstract

Reply with the JSON object only.
""")

# Worked examples, reusing abstracts above (example papers are excluded from
# the dataset). Every span is checked against its abstract at import time.
_EX_P3 = ("Reduction of one-loop tensor 5-point integrals",
    "A new method for the reduction of one-loop tensor 5-point integrals to "
    "related 4-point integrals is proposed. In contrast to the usual "
    "Passarino-Veltman reduction and other methods used in the literature, this "
    "reduction avoids the occurrence of inverse Gram determinants, which "
    "potentially cause severe numerical instabilities in practical calculations. "
    "Explicit results for the 5-point tensor coefficients are presented up to "
    "rank 4. The expressions for the reduction of the relevant 1-, 2-, 3-, and "
    "4-point tensor coefficients to scalar integrals are also included; apart "
    "from these standard integrals no other integrals are needed.")

# (label, (title, abstract), answer)
_EXTRACT_EXAMPLES = [
    ("Several METHOD items, including a dataset; a gap stated as background contrast",
     _EX_M1,
     {"TASK": ["question answering from unstructured text"],
      "METHOD": ["a two-step approach to question answering from unstructured text, "
                 "consisting of a retrieval step and a comprehension step",
                 "an RNN based attention model with a novel mixture mechanism for "
                 "selecting answers from either retrieved articles or a fixed vocabulary",
                 "a hand-crafted model and a neural model for ranking relevant articles",
                 "WikiMovies dataset"],
      "RESULT": ["We achieve state-of-the-art performance on WikiMovies dataset, "
                 "reducing the error by 40%",
                 "the importance of each of the introduced components"],
      "POSITIONING": ["Information sources like Wikipedia, however, are not well "
                      "structured and difficult to utilize in comparison with "
                      "Knowledge Bases (KBs)"]}),

    ("Limitations of earlier work are POSITIONING; general background is not TASK",
     _EX_M2,
     {"TASK": ["ASR, G2P and machine translation between two languages with similar "
               "sentence structures"],
      "METHOD": ["a novel attention mechanism that has local and monotonic properties",
                 "Various ways to control those properties are also explored"],
      "RESULT": ["the proposed encoder-decoder model with local monotonic attention "
                 "could achieve significant performance improvements and reduce the "
                 "computational complexity in comparison with the one that used the "
                 "standard global attention architecture"],
      "POSITIONING": ["it is computationally expensive and often produces misalignment "
                      "on the longer input sequence",
                      "it does not fit with monotonous or left-to-right nature in "
                      "several tasks, such as automatic speech recognition (ASR), "
                      "grapheme-to-phoneme (G2P), etc"]}),

    ("Physics: one sentence can state both TASK and METHOD",
     _EX_P3,
     {"TASK": ["the reduction of one-loop tensor 5-point integrals to related "
               "4-point integrals"],
      "METHOD": ["A new method for the reduction of one-loop tensor 5-point integrals "
                 "to related 4-point integrals"],
      "RESULT": ["Explicit results for the 5-point tensor coefficients are presented "
                 "up to rank 4",
                 "The expressions for the reduction of the relevant 1-, 2-, 3-, and "
                 "4-point tensor coefficients to scalar integrals are also included"],
      "POSITIONING": ["In contrast to the usual Passarino-Veltman reduction and other "
                      "methods used in the literature, this reduction avoids the "
                      "occurrence of inverse Gram determinants, which potentially cause "
                      "severe numerical instabilities in practical calculations"]}),

    ("A short talk abstract: mentioning results without stating them gives []",
     _EX_P1,
     {"TASK": ["the evaluation of one-loop amplitude of arbitrary scattering processes"],
      "METHOD": ["the reduction to scalar integrals is performed at the integrand level"],
      "RESULT": [],
      "POSITIONING": []}),
]


def _render_extract_examples(examples: list) -> str:
    parts = ["WORKED EXAMPLES", ""]
    for i, (label, (title, abstract), ans) in enumerate(examples, 1):
        parts += [f"--- Example {i}: {label} ---",
                  f"Title: {title}", f"Abstract: {abstract}", "",
                  "Answer:", json.dumps(ans, indent=2, ensure_ascii=False), ""]
    return "\n".join(parts)


def _check_extract_examples() -> None:
    for label, (_, abstract), ans in _EXTRACT_EXAMPLES:
        for a in ASPECTS:
            assert len(ans[a]) <= EXTRACT_MAX_SPANS, (label, a)
            for span in ans[a]:
                assert span in abstract, f"example span not verbatim ({label}, {a}): {span!r}"


_check_extract_examples()

EXTRACT_SYSTEM_MESSAGE = EXTRACT_SYSTEM_PROMPT + "\n" + _EXTRACT_TEMPLATE.substitute(
    max_spans=EXTRACT_MAX_SPANS, examples=_render_extract_examples(_EXTRACT_EXAMPLES))


def build_extraction_messages(title: str, abstract: str) -> list[dict]:
    """Chat messages for extracting the aspect spans of one abstract: the shared
    system message (identical for every paper, so it can be cached) and the paper."""
    paper = _EXTRACT_PAPER_TEMPLATE.substitute(title=(title or "").strip(),
                                               abstract=(abstract or "").strip())
    return [{"role": "system", "content": EXTRACT_SYSTEM_MESSAGE},
            {"role": "user", "content": paper}]


def extraction_cache_key() -> str:
    """prompt_cache_key for extraction requests (all share one system message)."""
    return f"facet-extract-{EXTRACT_PROMPT_VERSION}"


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                         "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def _locate(span: str, abstract: str) -> tuple[int, int] | None:
    """(start, end) of span in abstract: exact match first, then ignoring
    differences in whitespace and in quote/dash characters only."""
    i = abstract.find(span)
    if i >= 0:
        return i, i + len(span)
    words = span.translate(_QUOTES).split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, abstract.translate(_QUOTES))   # same length: offsets carry over
    return (m.start(), m.end()) if m else None


def parse_extraction(text: str, abstract: str) -> dict:
    """Parse and check an extraction reply against the abstract it came from.

    Returns {"aspects": {aspect: [{"text", "start", "end"}, ...]},
             "rejected": [{"aspect", "text"}, ...]}.
    "text" is always the abstract's own characters (abstract[start:end]). Spans
    not found verbatim are rejected, not repaired; duplicates within an aspect
    are dropped; at most EXTRACT_MAX_SPANS are kept per aspect.
    Raises ValueError if the reply is not usable (re-ask the model then).
    """
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text or "", re.S)
        if not m:
            raise ValueError("no JSON object in reply")
        obj = json.loads(m.group(0))
    aspects, rejected = {}, []
    for a in ASPECTS:
        spans = obj.get(a)
        if spans is None:
            raise ValueError(f"missing {a}")
        if isinstance(spans, str):
            spans = [spans] if spans.strip() else []
        if not isinstance(spans, list):
            raise ValueError(f"{a} is not a list")
        kept, seen = [], set()
        for s in spans:
            s = str(s).strip()
            if not s:
                continue
            loc = _locate(s, abstract)
            if loc is None:
                rejected.append({"aspect": a, "text": s})
                continue
            if loc in seen:
                continue
            seen.add(loc)
            kept.append({"text": abstract[loc[0]:loc[1]], "start": loc[0], "end": loc[1]})
        aspects[a] = sorted(kept, key=lambda d: d["start"])[:EXTRACT_MAX_SPANS]
    return {"aspects": aspects, "rejected": rejected}
