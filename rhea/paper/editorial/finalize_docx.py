#!/usr/bin/env python
"""Turn the tracked revision of the paper into one clean document for submission.

usage: python finalize_docx.py <tracked.docx> <clean.docx>
  1. accepts every tracked change and removes every comment (anchors, references and the comments part),
  2. rewrites the passages that spoke about "this revision", left open notes or duplicated statements,
  3. numbers tables and figures in order of appearance (Table 1a/1/1b/... -> 1..15, Figure 1a/1..7 -> 1..8) and updates
     every reference to them,
  4. checks that no tracked change, comment, open note or old number is left.
Paragraphs are addressed by their leading text and the script stops if one is not found. Standard library only.
"""
import html
import re
import sys
import zipfile
from xml.sax.saxutils import escape

SRC, DST = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(SRC)
d = z.read("word/document.xml").decode("utf-8")

# ---------------------------------------------------------------- 1. accept changes, drop comments
d = re.sub(r"<w:del [^>]*>.*?</w:del>", "", d, flags=re.S)
d = re.sub(r"<w:ins [^>]*/>", "", d)
d = re.sub(r"<w:ins [^>]*>", "", d).replace("</w:ins>", "")
d = re.sub(r"<w:commentRange(Start|End) [^>]*/>", "", d)
d = re.sub(r'<w:r><w:rPr><w:rStyle w:val="CommentReference"/></w:rPr><w:commentReference [^>]*/></w:r>', "", d)
d = d.replace("<w:rPr></w:rPr>", "")

i0 = d.index("<w:body>") + len("<w:body>")
i1 = d.rindex("<w:sectPr")
blocks = re.findall(r"<w:p[ >].*?</w:p>|<w:p/>|<w:tbl>.*?</w:tbl>", d[i0:i1], flags=re.S)
assert "".join(blocks) == d[i0:i1]


def plain(b):
    return html.unescape(re.sub(r"<[^>]+>", "", b))


def T(n):       # final table / figure number, protected from the renumbering pass
    return "⟦%s⟧" % n


# ---------------------------------------------------------------- 2a. whole-paragraph rewrites (None = delete)
PARA = {
    "Technical report revised 30 November 2026": "Technical report, 30 November 2026",
    "Reinforcement learning with verifiable rewards and length penalties is an established approach.":
        "Reinforcement learning with verifiable rewards and length penalties is an established approach. Arora and Zanette [15] already study a correctness-gated length reward, coefficient sweeps including zero, and multiple seeds. We extend that empirical design to a hybrid Mamba-MoE checkpoint and a cricket task alongside GSM8K, adding token-budget and concise-prompt baselines for the unadapted checkpoint, a control without advantage standardisation, measured GPU energy at several serving concurrencies, a serving-parser failure investigation on identical outputs, and training-system profiling.",
    "A multi-seed evaluation of training with no explicit length term":
        "A multi-seed evaluation of training with no explicit length term, with token-budget and concise-prompt baselines for the unadapted checkpoint that separate budget effects from other gains.",
    "Accuracy, output-token, throughput and GPU-energy measurements for fixed coefficients":
        "Accuracy, output-token, throughput and GPU-energy measurements for fixed coefficients on two numeric-answer tasks, extending an existing experimental design [15] to this model and hardware, with question-level bootstrap intervals and a control that removes the group standardisation of the advantage.",
    "A documented reward and serving-parser mismatch involving repeated answers":
        "A documented reward and serving-parser mismatch involving repeated answers, measured by scoring identical raw outputs through the training and serving parsers, with an unchanged rerun and a format-aware reward as controls.",
    "We use GRPO as implemented in NVIDIA NeMo RL":
        "We use GRPO as implemented in NVIDIA NeMo RL (commit a03ffa1; Automodel 0.6.1 backend, commit b916107; torch 2.14.0; transformers 5.16.1), with generation by vLLM 0.33 on the same GPUs as the trainer and rewards from a NeMo Gym environment (commit 9e2e5d0). The base model is pinned to revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9. Each step samples 64 questions and 8 answers per question (512 answers) at temperature 1.0 and top-p 0.95, with at most 4,096 new tokens. Each sweep run has 60 steps, comprising 3,840 prompt draws and 30,720 sampled answers; these counts do not by themselves establish the number of unique questions. Optimiser: AdamW with learning rate 1e-4, betas (0.9, 0.999), epsilon 1e-8 and no weight decay; the learning rate rises linearly from 0.1 to 1 times its value over the first 10 steps and is constant afterwards; gradient-norm clipping at 1.0; ratio clipping 0.2; no KL penalty. One optimiser step is taken per training step over all 512 answers. After every step the LoRA weights are merged and pushed to the generation engines.",
    "Runs. Cricket: c = 0 and 1.0 with three seeds":
        "Runs. Cricket: c = 0 and 1.0 with three seeds, c = 0.1 and 0.4 with five seeds, each baseline with three seeds (22 runs). GSM8K: c = 0, 0.1 and 0.4 with three seeds, each baseline with two seeds (13 runs). In total, 6 runs use c = 0, 19 use a fixed positive c, and 10 use adaptive controllers (5 per controller). Seed counts differ across settings: seeds 1 to 3 on cricket and seeds 1 and 2 on GSM8K were run first, and seeds 4 and 5 for c = 0.1 and 0.4 on cricket and seed 3 on GSM8K were added after the first results had been inspected, so the seed counts were not fixed in advance. Five control runs on GSM8K (60 steps, same recipe) are reported separately from this 35-run sweep: c = 0, 0.1 and 0.4 with seed 1 and the group standard-deviation division removed; an unchanged rerun of c = 0.4 with seed 3; and c = 0.4 with seed 3 and a format-aware reward (Sections 4.5 and 4.9).",
    "[AUTHOR TO CONFIRM": None,
    "Energy per answer and counter-based repeats.": None,
    "The demonstrated issue is a reward-specification and parser-consistency failure.":
        "The demonstrated issue is a reward-specification and parser-consistency failure. Adjusted estimates do not establish recovery of the underlying reasoning accuracy: the GSM8K c = 0.4 run retains 386 non-doubled errors out of 5,276 answers (7.3%), and its separate raw-text probe scores 91.81%. The probes use one answer per question rather than the harness’s four and are not paired rescoring of identical generations; the replay below provides that comparison.",
    "Historical comparison. Distilled-trace and historical RL results":
        "Historical comparison. Distilled-trace and historical RL results come from a different adapter and a different scoring script than the common-harness results (Section 4.7); no controlled training-method advantage follows.",
    "Attribution and reproducibility.":
        "Attribution and reproducibility. Token-budget and concise-prompt baselines are paired by question, not by generation, and the cricket remainder is measured in-distribution. The normalisation control has one seed on one task. Generation sampling is seeded by worker placement and is not controlled by the run seed, so runs are not exactly repeatable. The experiment code and per-run records have not yet been released publicly. The observed shortening and budgeted accuracy gains remain valid measurements without establishing their mechanism.",
    "Figures 1 to 7 are generated by paper/make_figures.py":
        "Figure " + T(1) + " is generated by make_control_figure.py from the per-run result table of the control analysis. Figures " + T(2) + " to " + T(8) + " are generated by paper/make_figures.py from the run data in paper-report/data/ (the same files and parsing code as the tables) and written to paper/figures/ as SVG. The scripts use only the Python standard library, are deterministic, and print the values they plot so that they can be checked against the tables. One colour, marker, hatch and dash pattern is used for each setting in Figures " + T(2) + " to " + T(8) + ".",
    "Repository paths identify the experiment artifacts":
        "Availability: the cricket dataset, its source data and the base model are public at the revisions listed above. The experiment code, configurations and per-run records are held in an internal repository and have not yet been released publicly; the paths above identify them within that repository.",
}

out, used = [], set()
for b in blocks:
    key = None
    if b.startswith("<w:p"):
        t = plain(b)
        key = next((k for k in PARA if t.startswith(k)), None)
    if key is None:
        out.append(b)
        continue
    assert key not in used, key
    used.add(key)
    if PARA[key] is None:
        continue
    j = b.index("</w:pPr>") + len("</w:pPr>") if "</w:pPr>" in b else b.index("<w:pPr/>") + len("<w:pPr/>")
    out.append(b[:j] + '<w:r><w:t xml:space="preserve">%s</w:t></w:r></w:p>' % escape(PARA[key]))
assert not set(PARA) - used, set(PARA) - used

# body paragraphs and list items: lead-in words are plain text in this document (captions keep their bold label)
for k, b in enumerate(out):
    if b.startswith("<w:p") and "TableCaption" not in b[:160] and '"Caption"' not in b[:160] and "Heading" not in b[:160]:
        m = re.match(r"(<w:p>(?:<w:pPr/>|<w:pPr>.*?</w:pPr>))<w:r><w:rPr><w:b/></w:rPr>", b, flags=re.S)
        if m:
            out[k] = m.group(1) + "<w:r>" + b[m.end():]


# Section 3.3: define the reward and the controllers before the advantage that is built from them
def find(start):
    hits = [k for k, b in enumerate(out) if b.startswith("<w:p") and plain(b).startswith(start)]
    assert len(hits) == 1, (start, hits)
    return hits[0]


a0, a1 = find("Advantage and loss"), find("Parsers. Training used")
assert a1 - a0 == 3 and plain(out[a0 + 1]).startswith("Because the group standard deviation") and plain(out[a0 + 2]).startswith("Seeds. The run seed")
moved = out[a0:a1 + 1]
del out[a0:a1 + 1]
r0 = find("Runs. Cricket")
out[r0:r0] = moved
d = d[:i0] + "".join(out) + d[i1:]

# ---------------------------------------------------------------- 2b. sentence-level rewrites (text as stored in the XML)
SUB = [
    ("Advantage and loss (verified from the saved configuration of every run and the NeMo RL source).</w:t></w:r><w:r><w:t xml:space=\"preserve\"> For each question",
     "Advantage and loss. The following is taken from the saved configuration of every run and the NeMo RL source. For each question"),
    ("The control runs added in this revision used 5 further training runs (132 GPU-hours, 68 kWh) and about 25 one-node jobs for evaluation, raw-output collection and rescoring.",
     "The five control runs took a further 132 GPU-hours and 68 kWh, and the control evaluations, raw-output collection and rescoring about 25 one-node jobs."),
    (", but the present measurements do not identify which truncated answers would become correct with more tokens.",
     "; Table " + T(1) + " and Figure " + T(1) + " test this by evaluating the unadapted checkpoint with larger token limits and with a concise-prompt instruction."),
    ("The earlier statement that recovering truncated answers could explain a substantial share of the accuracy increase is confirmed for GSM8K and for about two thirds of the cricket increase.",
     "Recovered truncation thus accounts for the GSM8K accuracy gain and for about two thirds of the cricket gain."),
    ("has about 0.57 percentage points lower accuracy using the rounded table means for 3.7 times fewer tokens",
     "has 0.56 percentage points lower accuracy (95% interval 0.38 to 0.75, Table " + T(4) + ") for 3.7 times fewer tokens"),
    (" The base model's energy per answer is 81.71 mWh (Section 4.6 quoted 81.83 from a product of means).", ""),
    ("for the settings of Tables 1 and 3.", "for the settings of Tables " + T(2) + " and " + T(7) + "."),
    ("Both affected GSM8K runs use seed 3, which fixes question order; the role of data order has not been isolated.",
     "Both affected GSM8K runs use seed 3; an unchanged rerun of one of them did not repeat (Table " + T(10) + "), so the seed does not determine the outcome."),
    ("Its rate, its cause and the effect of a format-aware reward need several runs per arm.",
     "Its rate, its cause and the effect of a format-aware reward need several runs per arm. Aligning the training and serving parsers, and stopping generation at the first final-answer line, are further candidate fixes that were not tested."),
    ("(Tables 1 to 3, Figure 5)", "(Tables " + T(3) + " and " + T(6) + ", Figure " + T(6) + ")"),
    ("The base model’s 94.73 mWh per correct answer and 86.38% accuracy imply approximately 81.83 mWh per generated answer; per-setting adapter means require per-run calculations.",
     "The base model uses 94.73 mWh per correct answer and 81.71 mWh per generated answer; Tables " + T(3) + " and " + T(6) + " give both quantities for every setting."),
    ("Question-level paired bootstrap intervals are now reported (Tables 1a to 2a, 4c and 7);",
     "Question-level paired bootstrap intervals are reported (Tables " + ", ".join(T(n) for n in (1, 3, 4, 6, 10)) + " and " + T(15) + ");"),
    (" Generated by paper/editorial/make_control_figure.py.", ""),
    ("are in paper/editorial/results/ (per_run.tsv", "are in the result tables of the control analysis (per_run.tsv"),
    ("Configuration audit: paper/editorial/config_audit.md.", "Configuration audit: config_audit.md."),
    ("(paper/editorial/results/analysis/config_diffs.tsv)", "(config_diffs.tsv)"),
    ("Controls of this revision: nemotron/ctrl_submit.sh", "Control experiments: nemotron/ctrl_submit.sh"),
    ("This identity must be applied per run before averaging over seeds; multiplying two setting means does not generally recover mean energy per answer. The single evaluation per adapter and single concurrency do not quantify repeatability or establish optimal serving utilisation.",
     "Both quantities are computed per run and then averaged over seeds; multiplying two setting means does not generally recover mean energy per answer. The sweep has a single evaluation per adapter at a single concurrency, which does not quantify repeatability or establish optimal serving utilisation; Section 4.6 adds repeat measurements that read the GPU's cumulative energy counter every second at concurrencies 16, 64 and 128."),
    ("Detector, extra run and onset.", "Detector and onset."),
    ("A first version of the rule, counting final-answer lines over the whole raw output, would have rejected 243", "Counting final-answer lines over the whole raw output instead would reject 243"),
    ("in neither of the 2 new runs at an affected setting", "in neither of the two control runs at an affected setting"),
    ("scores of the new collection (", "scores of this collection ("),
    ("Both evaluations are kept and labelled; neither", "Both evaluations are reported as measured; neither"),
    ("The included spare jobs affect allocation-level cost; their contribution has not been separated per setting.", "Table " + T(13) + " separates the contribution of these spare jobs per setting."),
    (" No harder or out-of-domain benchmark and no capability-regression check were run, so the narrowed scope stands.", ""),
    ("Clean setting means differ by less than one percentage point, but no uncertainty analysis establishes equivalence.", "Clean setting means differ by less than one percentage point; Table " + T(6) + " gives question-level intervals, and no equivalence is claimed."),
    ("analyses paper/editorial/analysis.py and replay_summary.py", "analyses analysis.py and replay_summary.py"),
]
for a, b in SUB:
    a2 = a if "<w:" in a else escape(a)
    assert d.count(a2) == 1, (a[:70], d.count(a2))
    d = d.replace(a2, b if "<w:" in a else escape(b))

# ---------------------------------------------------------------- 3. number tables and figures in order of appearance
TMAP = {"1a": 1, "1": 2, "1b": 3, "1c": 4, "2": 5, "2a": 6, "3": 7, "4": 8, "4a": 9, "4c": 10, "4b": 11, "5": 12, "5a": 13, "6": 14, "7": 15}
FMAP = {"1a": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7, "7": 8}
d = re.sub(r"\b(Table|Figure) (\d+[a-c]?)\b", lambda m: "%s %s" % (m.group(1), T((TMAP if m.group(1) == "Table" else FMAP)[m.group(2)])), d)
assert not re.search(r"\b(Tables|Figures) \d", d), re.findall(r"\b(?:Tables|Figures) \d[^<]{0,30}", d)
d = d.replace("⟦", "").replace("⟧", "")

# captions must now run 1..15 and 1..8 in document order
text = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</w:p>", "\n", d)))
caps_t = [int(x) for x in re.findall(r"^Table (\d+)\. ", text, flags=re.M)]
caps_f = [int(x) for x in re.findall(r"^Figure (\d+)\. ", text, flags=re.M)]
assert caps_t == list(range(1, 16)), caps_t
assert caps_f == list(range(1, 9)), caps_f

# ---------------------------------------------------------------- 4. checks
for bad in ("<w:ins ", "<w:del ", "commentR", "AUTHOR", "this revision", "paper/editorial", "now reported", "earlier statement", "to be supplied",
            "not yet confirmed", "remains to be reconciled", "requires verification", "revised 30 November"):
    assert bad not in d, bad
import xml.dom.minidom  # noqa: E402
xml.dom.minidom.parseString(d.encode("utf-8"))

rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
rels = re.sub(r'<Relationship [^>]*Target="comments.xml"[^>]*/>', "", rels)
ct = z.read("[Content_Types].xml").decode("utf-8")
ct = re.sub(r'<Override PartName="/word/comments.xml"[^>]*/>', "", ct)
assert "comments" not in rels and "comments" not in ct
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zo:
    for info in z.infolist():
        if info.filename == "word/comments.xml":
            continue
        data = z.read(info.filename)
        if info.filename == "word/document.xml":
            data = d.encode("utf-8")
        elif info.filename == "word/_rels/document.xml.rels":
            data = rels.encode("utf-8")
        elif info.filename == "[Content_Types].xml":
            data = ct.encode("utf-8")
        zo.writestr(info, data)
open(DST + ".txt", "w", encoding="utf-8", newline="\n").write(text)
print(f"{DST}: {len(used)} paragraphs rewritten, {len(SUB)} passages edited, tables 1-{caps_t[-1]}, figures 1-{caps_f[-1]}, "
      f"{text.count(chr(10))} paragraphs, {len(text.split())} words; no tracked changes, no comments")
