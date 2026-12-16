# FACET — Aspect Definitions (provisional, v0.1)

Status: prototype, CS papers only. Aspect set may change after calibration.
Scope: used by the LLM annotator and by human validators to grade how a cited
paper **R** relates to the citing paper **M**, aspect by aspect, from the two
abstracts only.

---

## 1. General principles

1. **Directional, not symmetric.** Each grade answers: *"How does R bear on M's
   aspect a?"* It is not "how similar are the two abstracts on aspect a".
2. **Abstract-only.** Use only the title and abstract of M and R. Anything
   known from outside (full text, reputation of the paper, later work) is not
   evidence. If outside knowledge influenced a judgement, set
   `outside_knowledge = true`.
3. **Shared words are not evidence.** Two abstracts both saying "alignment",
   "attention" or "community" do not establish a link. The link must be about
   what the papers *do*, *address* or *find*.
4. **One primary relation.** Before grading, name the single dominant relation
   of R to M (see §4). That relation decides which aspect gets the high grade.
   Any *other* aspect may receive H or E only with its own, separate quoted
   evidence span from R's abstract.
5. **Presence before relevance.** For each aspect, first decide whether M's
   abstract states it and whether R's abstract states it. If either is absent,
   the aspect is **N/A** for that pair — not L, not N.
6. **Grade each aspect independently.** Do not let a high grade on one aspect
   raise the others. A paper can be essential on METHOD and irrelevant on TASK.
7. **E is rare.** Most references in a paper are background.

---

## 2. Grade scale (applies to every aspect)

| Grade | Value | Meaning |
|---|---|---|
| **E** — Essential | 4 | M directly depends on R for this aspect: uses, extends, replaces, or adopts it. |
| **H** — High | 3 | R is directly comparable to M on this aspect, or R explicitly states/addresses the same specific point. |
| **M** — Medium | 2 | An indirect but real link: related variant, same sub-problem from another angle, complementary finding. |
| **L** — Low | 1 | Same broad area only; the aspect is present in both but the connection is generic. |
| **N** — None | 0 | Aspect is present in both abstracts, but they are unrelated. |
| **N/A** | — | Aspect not stated in M's abstract or in R's abstract. Excluded from that aspect's ranking. |

Optional `+` / `−` modifiers may be used within a grade (e.g. `H−`) when the
annotator hesitates between two adjacent levels.

Where an aspect's own grade criteria (§3) differ from this general scale, the
aspect criteria take precedence.

N/A is normally decided from the presence check, before grading. The grader
may still return N/A if, on reading both full abstracts, M or R does not
actually state the aspect (the presence check was wrong). It must then say
which paper lacks it. N/A is never used for a weak link; that is L or N.

---

## 3. Aspects

### 3.1 TASK — the problem being solved

**M's aspect:** the specific problem M sets out to solve (input → output,
setting, constraints). Not the research area.

**Present if:** the abstract states what problem is addressed
(e.g. "end-to-end speech recognition", "open-domain QA from unstructured text",
"community detection in large graphs").

| Grade | Criterion |
|---|---|
| E | M explicitly takes on R's problem formulation (e.g. "we address the task introduced in R"). Rare from abstracts. |
| H | Same specific problem and setting. |
| M | Same problem in a different setting, or a sub-/super-problem (e.g. reading comprehension vs. retrieval-plus-comprehension QA). |
| L | Same research area, different problem. |
| N | Different problem altogether. |

Boundary rules:
- Same area ≠ same task. "Both are NLP" is L at most.
- Properties of a solution (fast, scalable, online) are **not** TASK. They
  belong to METHOD or RESULT unless M states them as the problem itself.

Example (1705.08091, local monotonic attention): attention-based end-to-end ASR
(1412.1602) → TASK **H**. Image captioning (1412.2306) → TASK **N**.

---

### 3.2 METHOD — the approach, technique, model or resource

**M's aspect:** how M solves the problem — model, algorithm, mechanism,
training setup, analysis technique.

**Sub-label DATA (CS prototype only).** Datasets, benchmarks, corpora and
evaluation resources are graded under METHOD and additionally tagged
`sublabel = DATA`. For non-CS fields DATA is simply rolled into METHOD.

**Present if:** the abstract describes the technique or resource used, at
least at the level of its mechanism.

| Grade | Criterion |
|---|---|
| E | M uses, extends, or replaces R's method; or M evaluates on a dataset/benchmark that R introduces (`DATA`). Both papers merely using the same benchmark is not E: that is H on RESULT. |
| H | R proposes a directly competing mechanism for the same purpose, or an analogous mechanism that plays the same role in M's approach even though R applies it to a different task (same idea, different realisation). |
| M | Related technique family, or a similar mechanism that plays a different role than in M. |
| L | Generic shared building block (e.g. "both use RNNs", "both use an optimiser"). |
| N | Unrelated techniques. |

Boundary rules:
- Analogous mechanism counts even across tasks. Pointer Sentinel's
  copy-or-generate mixture (1609.07843) is **H** on METHOD for 1703.08885,
  although its task is language modelling.
- Ubiquitous tools (Adam, dropout, generic encoder-decoder) are L or N unless
  M's abstract names them as central.
- If M's abstract does not say which dataset it uses, R's dataset cannot be
  graded as E from the abstract alone.

Examples:
- 1409.0473 (global soft attention) for 1705.08091, which replaces global
  attention → METHOD **E** (primary relation: REPLACES).
- 1606.03126 introduces WikiMovies, on which 1703.08885 reports results →
  METHOD **E**, `sublabel = DATA`.

---

### 3.3 RESULT — findings and empirical outcomes

**M's aspect:** what M reports finding — performance claims, comparisons,
empirical or theoretical results.

**Present if:** the abstract reports an outcome (numbers, comparisons,
qualitative findings, proofs).

| Grade | Criterion |
|---|---|
| E | M's result is defined relative to R's result (M reproduces, refutes, or explicitly beats R's reported number). |
| H | R reports results on the same benchmark/metric as M, so the outcomes are directly comparable. |
| M | Comparable outcome on a related benchmark, or a finding that complements M's. |
| L | Results in the same area, not comparable. |
| N | Unrelated findings. |

Boundary rules:
- Complementary results score at most **M**.
- A survey or benchmark-comparison paper (e.g. 0908.1062) can be RESULT M if it
  reports which methods perform best on the same kind of data M evaluates on.

---

### 3.4 POSITIONING — motivation, gap and contrast

**M's aspect:** why M is needed — the limitation, gap or open problem M states,
and what M positions itself against.

**Present if:** M's abstract states a limitation of existing work, a gap, or a
motivation. **If M states none, POSITIONING is N/A for every reference of M.**

| Grade | Criterion |
|---|---|
| E | R's abstract states the exact limitation M is built to fix, and M's framing follows it. Rare. |
| H | R's abstract explicitly states or demonstrates the same specific limitation, or explicitly addresses the same gap. |
| M | R exhibits the limitation without stating it (R is the kind of approach M criticises), or R states a related but different limitation. |
| L | R mentions a generic difficulty of the area. |
| N | No bearing on M's motivation. |

Boundary rules:
- Being the *target* of M's criticism is usually already captured by METHOD
  (REPLACES / COMPETES). Under the one-primary-relation rule, that alone gives
  POSITIONING **M** at most. H needs R's own abstract to state the limitation.
- Example: 1609.06773 says attention lacks left-to-right constraints and
  misaligns on long inputs — the same limitation 1705.08091 states →
  POSITIONING **H**.

---

## 4. Primary relation (choose exactly one per pair)

| Relation | Meaning | Aspect it points to |
|---|---|---|
| USES | M uses R's method, tool or data | METHOD (E) |
| EXTENDS | M builds on and extends R | METHOD (E) |
| REPLACES | M proposes an alternative to R's approach | METHOD (E) |
| COMPETES | R solves the same task differently | TASK (H) or METHOD (H) — pick the stronger one and record it as `primary_aspect`; the other aspect follows the separate-evidence rule |
| ANALOGOUS | R has an analogous mechanism for a different task | METHOD (H) |
| COMPARES | R's results are directly comparable to M's | RESULT |
| MOTIVATES | R states the gap or limitation M addresses | POSITIONING |
| COMPLEMENTS | R's findings complement M's | RESULT (M at most) |
| BACKGROUND | General context only | none above L by default |

The primary relation fixes which aspect may receive the top grade without
additional evidence. All other aspects need their own quoted span for H/E,
and are at most M without one.

Caps:
- COMPLEMENTS: RESULT is at most M.
- BACKGROUND: every aspect is at most L by default, and at most M with its
  own quoted span from R's abstract supporting it on that aspect. Never H or
  E: evidence that strong means the primary relation is wrong, and the pair
  should be flagged for review.

Relation doubt: whenever the primary relation's rule (a cap, or the
separate-evidence rule) holds an aspect's grade below what the abstracts
support, the grader keeps the allowed grade but sets `relation_doubt = true`
for that aspect and explains why. Any such flag marks the pair for review of
its primary relation.

Precedence: an aspect's own criteria and boundary rules (§3) always win over
the primary relation. The relation can only hold a grade down, never raise
it. Example: USES on an unnamed dataset still cannot give METHOD/DATA E.

Relation mismatch: the opposite check, done by the pipeline after grading.
Each relation implies a minimum grade on the aspect it points to:

| Relation | Minimum on its aspect |
|---|---|
| USES, EXTENDS, REPLACES | E (METHOD) |
| COMPETES | H (its `primary_aspect`) |
| ANALOGOUS | H (METHOD) |
| COMPARES | H (RESULT) |
| MOTIVATES | H (POSITIONING) |

A lower grade adds the flag `relation_mismatch`, and an N/A on that aspect
adds `relation_target_na`. Both mark the pair for review.

---

## 5. Overall relevance (aspect-free)

In addition to the per-aspect grades, give **one holistic grade** (E/H/M/L/N)
for how important R is to M overall, ignoring aspects. This is not an average
of the aspect grades. It is used to show that aspect rankings differ from
overall relevance, not just from cosine similarity.

---

## 6. Output record (per M–R pair)

```json
{
  "primary_relation": "REPLACES",
  "primary_aspect": null,
  "aspects": {
    "TASK":        {"present_M": true, "present_R": true,  "grade": "M",  "evidence": "...", "relation_doubt": false},
    "METHOD":      {"present_M": true, "present_R": true,  "grade": "E",  "sublabel": null, "evidence": "...", "relation_doubt": false},
    "RESULT":      {"present_M": true, "present_R": true,  "grade": "M",  "evidence": "...", "relation_doubt": false},
    "POSITIONING": {"present_M": true, "present_R": false, "grade": "N/A", "evidence": "", "relation_doubt": false}
  },
  "overall": "H",
  "confidence": "sure",
  "outside_knowledge": false,
  "needs_review": false
}
```

`primary_aspect` is `"TASK"` or `"METHOD"` when the relation is COMPETES,
otherwise `null`.

`relation_doubt` is the grader's per-aspect flag (always `false` for an
aspect that was N/A before grading, since no grading call is made).
`needs_review` is set by the pipeline: `true` if any aspect has
`relation_doubt = true`, a cap was violated, or the grades contradict the
primary relation (`relation_mismatch`, `relation_target_na`; see §4).

Evidence is a short quoted span from R's abstract (and M's, where needed) for
every grade of M or above. Each evidence field holds exactly one span; quotes
joined with ";" or "|" fail the span check. The pipeline checks every quoted span against the
abstract it claims to quote, ignoring case, whitespace and curly vs straight
quotes. A span shortened with "..." passes if every piece has at least three
words and occurs in the abstract, in order.

Grades with a `+`/`−` modifier keep the numeric value of their base grade
(`H−` = 3); the modifier records hesitation only.

---

## 7. Decisions and open questions

Decided:
- POSITIONING stays a single aspect (no split into MOTIVATION / CONTRAST).
- Prototype covers CS papers only.

Open (decide from prototype results):
- Whether TASK and RESULT stay separate, given their high correlation in the
  pilot (ρ 0.97 on 1703.08885).

Deferred (after CS prototype):
- Physics and mathematics: METHOD likely needs to mean "technique / proof
  approach"; DATA is rolled into METHOD there.