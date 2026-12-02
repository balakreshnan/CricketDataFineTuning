#!/usr/bin/env python
"""Apply the revision of 30 November 2026 (editorial controls) to the shared Word file as TRACKED CHANGES.

usage: python apply_revision_docx.py <in.docx> <out.docx>
Every new paragraph, table row and figure is a tracked insertion and every replaced text a tracked deletion plus
insertion (author AUTHOR), so each change can be accepted or rejected in Word. The editor's comments, their anchors
and all other parts of the file are kept as they are. Paragraphs are addressed by a leading text fragment, so the
script stops if the document no longer matches. Numbers come from paper/editorial/results (see REVISION_1130.md).
Standard library only.
"""
import os
import re
import struct
import sys
import time
import zipfile
from xml.sax.saxutils import escape

SRC, DST = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
PNG = os.path.join(HERE, "figures", "png", "fig_controls.png")
AUTHOR = "Author revision (30 Nov controls)"
DATE = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
_id = [9000]


def chg(tag):
    _id[0] += 1
    return f'<w:{tag} w:id="{_id[0]}" w:author="{AUTHOR}" w:date="{DATE}"'


def runs(text, bold_all=False):
    """**bold** markup -> runs."""
    out = []
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        b = bold_all or i % 2 == 1
        out.append(f'<w:r>{"<w:rPr><w:b/></w:rPr>" if b else ""}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


def ins(inner):
    return f"{chg('ins')}>{inner}</w:ins>"


def P(text, style=None, ppr_extra="", bold_all=False):
    st = f'<w:pStyle w:val="{style}"/>' if style else ""
    return f"<w:p><w:pPr>{st}{ppr_extra}<w:rPr>{chg('ins')}/></w:rPr></w:pPr>{ins(runs(text, bold_all))}</w:p>"


BULLET = '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'


def LI(text):
    return P(text, "ListParagraph", BULLET)


def CAP(text):
    return P(text, "TableCaption", bold_all=True)


def FIGCAP(label, text):
    return P(f"**{label}** {text}", "Caption")


def SPACER():
    return f"<w:p><w:pPr><w:spacing w:after=\"60\"/><w:rPr>{chg('ins')}/></w:rPr></w:pPr></w:p>"


def TABLE(head, rows, weights):
    tot = sum(weights)
    ws = [int(9360 * w / tot) for w in weights]
    ws[-1] += 9360 - sum(ws)
    x = ('<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:tblBorders>'
         + "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>' for s in ("top", "bottom", "insideH", "left", "right", "insideV"))
         + '</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
         + "".join(f'<w:gridCol w:w="{w}"/>' for w in ws) + "</w:tblGrid>")
    for ri, row in enumerate([head] + rows):
        hdr = ri == 0
        x += f"<w:tr><w:trPr><w:cantSplit/>{'<w:tblHeader/>' if hdr else ''}{chg('ins')}/></w:trPr>"
        for w, cell in zip(ws, row):
            shade = '<w:shd w:fill="E7E6E6"/>' if hdr else ""
            rpr = '<w:rPr><w:b/><w:color w:val="000000"/></w:rPr>' if hdr else ""
            run = f'<w:r>{rpr}<w:t xml:space="preserve">{escape(str(cell))}</w:t></w:r>'
            x += (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shade}</w:tcPr><w:p><w:pPr><w:pStyle w:val="TableText"/>'
                  f'<w:keepNext w:val="0"/><w:rPr>{chg("ins")}/></w:rPr></w:pPr>{ins(run)}</w:p></w:tc>')
        x += "</w:tr>"
    return x + "</w:tbl>"


def PICTURE(rid, idx, name, cx, cy):
    r = ('<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
         f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{idx}" name="{name}"/>'
         '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
         '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
         f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{idx}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
         f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
         f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
         '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="0"/><w:jc w:val="center"/><w:rPr>{chg("ins")}/></w:rPr></w:pPr>'
            f"{ins(r)}</w:p>")


def REPLACE(block, text):
    """Tracked replacement of a paragraph's text. Comment anchors and the comment-reference run stay in place."""
    def deleted(m):
        r = m.group(0)
        if "commentReference" in r or "<w:t" not in r:
            return r
        r = re.sub(r"<w:t( [^>]*)?>", r'<w:delText xml:space="preserve">', r).replace("</w:t>", "</w:delText>")
        return f"{chg('del')}>{r}</w:del>"
    new, n = re.subn(r"<w:r>.*?</w:r>", deleted, block, flags=re.S)
    assert "<w:del " in new, block[:200]
    i = new.rindex("</w:del>") + len("</w:del>")
    return new[:i] + ins(runs(text)) + new[i:]


def APPEND(block, text):
    """Tracked insertion of text at the end of a paragraph (before a trailing comment-range end, if any)."""
    i = block.rindex("</w:r>") + len("</w:r>")
    if "commentReference" in block[block.rindex("<w:r>"):]:
        i = block.rindex("<w:commentRangeEnd")
    return block[:i] + ins(runs(" " + text)) + block[i:]


# ---------------------------------------------------------------- content
T1a = (["Condition", "Cricket accuracy % (95% interval)", "Tokens", "Cut off %", "GSM8K accuracy % (95% interval)", "Tokens", "Cut off %"],
       [["Unadapted, 4,096 tokens (original)", "86.38 (84.75-87.98)", "1,585", "9.77", "91.91 (90.54-93.16)", "776", "6.05"],
        ["Unadapted, concise prompt, 4,096", "89.04 (87.38-90.67)", "1,348", "5.83", "93.27 (92.00-94.45)", "659", "4.09"],
        ["Unadapted, 16,384 tokens", "94.92 (93.75-96.00)", "1,926", "0.54", "95.26 (94.18-96.27)", "1,143", "1.48"],
        ["Unadapted, 32,768 tokens", "95.83 (94.88-96.75)", "1,954", "0.04", "95.85 (94.84-96.76)", "1,287", "0.34"],
        ["c = 0 adapters, 4,096 (3 seeds)", "99.85 (99.74-99.93)", "925", "0.01", "95.73 (94.81-96.58)", "380", "0.74"]], [2.6, 1.9, 0.8, 0.8, 1.9, 0.8, 0.8])
T1b = (["Setting", "Seeds", "Accuracy % (95% interval) [seed range]", "Output tokens", "mWh per answer", "mWh per correct answer"],
       [["Base model", "2 evals", "86.38 (84.75-87.98)", "1,585", "81.71", "94.73"],
        ["c = 0", "3", "99.85 (99.74-99.93) [99.79-99.88]", "925", "54.14", "54.22"],
        ["c = 0.1", "5", "99.28 (99.11-99.44) [98.46-99.88]", "248", "18.34", "18.47"],
        ["c = 0.4", "5", "98.05 (97.77-98.31) [95.12-99.62]", "140", "12.33", "12.57"],
        ["c = 1.0", "3", "98.50 (98.01-98.93) [97.50-99.67]", "74", "9.45", "9.59"],
        ["Accuracy-gated 0.4", "3", "98.90 (98.60-99.18) [98.46-99.33]", "116", "11.38", "11.52"],
        ["Target-length controller", "3", "99.11 (98.87-99.33) [98.46-99.71]", "108", "11.71", "11.81"]], [1.7, 0.7, 3.0, 0.9, 1.0, 1.2])
T1c = (["Comparison (cricket unless stated)", "Accuracy difference, points (95% interval)", "Token ratio"],
       [["c = 0 minus base", "+13.47 (11.87 to 15.09)", "0.58"], ["c = 0.1 minus c = 0", "-0.56 (-0.75 to -0.38)", "0.27"],
        ["c = 0.4 minus c = 0", "-1.80 (-2.08 to -1.53)", "0.15"], ["c = 1.0 minus c = 0", "-1.35 (-1.83 to -0.90)", "0.08"],
        ["c = 1.0 minus c = 0.4", "+0.45 (-0.09 to 0.95)", "0.53"], ["Accuracy-gated minus fixed 0.4", "+0.85 (0.48 to 1.23)", "0.83"],
        ["Target-length minus fixed 0.4", "+1.06 (0.73 to 1.38)", "0.77"], ["Accuracy-gated minus fixed 0.1", "-0.38 (-0.72 to -0.05)", "0.47"],
        ["Target-length minus fixed 0.1", "-0.17 (-0.45 to 0.10)", "0.44"], ["GSM8K: c = 0 minus base", "+3.82 (2.99 to 4.71)", "0.49"]], [3, 3, 1])
T2a = (["Setting", "Seeds", "Accuracy % (95% interval) [seed range]", "Output tokens", "mWh per answer", "mWh per correct answer"],
       [["Base model", "1 eval", "91.91 (90.54-93.16)", "776", "35.75", "38.90"],
        ["c = 0", "3", "95.73 (94.81-96.58) [95.53-95.92]", "380", "24.21", "25.28"],
        ["c = 0.1", "3", "80.37 (79.47-81.22) [49.15-96.11]", "198", "13.58", "18.66"],
        ["c = 0.4", "3", "89.78 (88.76-90.74) [79.28-95.68]", "103", "9.30", "10.46"],
        ["Accuracy-gated 0.4", "2", "95.32 (94.32-96.24) [95.32-95.32]", "149", "11.18", "11.73"],
        ["Target-length controller", "2", "93.78 (92.68-94.81) [92.04-95.53]", "348", "21.25", "22.81"]], [1.7, 0.7, 3.0, 0.9, 1.0, 1.2])
T4a = (["Adapter", "Serving parser %, steps 50 / 55 / 60", "Training parser %, steps 50 / 55 / 60", "Correct only under training parser", "Doubled", "Outputs with more than one closing marker"],
       [["Cricket c = 0.4, seed 2", "95.92 / 95.88 / 93.54", "99.21 / 99.21 / 99.46", "79 / 80 / 142", "78 / 80 / 139", "147 / 124 / 326 of 2,400"],
        ["Cricket gated 0.4, seed 3", "99.08 / 98.21 / 98.46", "99.08 / 99.71 / 99.67", "0 / 36 / 29", "0 / 26 / 21", "0 / 1,311 / 1,471 of 2,400"],
        ["GSM8K c = 0.1, seed 3", "83.51 / 30.76 / 48.48", "95.45 / 94.96 / 95.11", "630 / 3,387 / 2,460", "629 / 3,386 / 2,458", "5,276 of 5,276 at each step"],
        ["GSM8K c = 0.4, seed 3", "1.86 / 16.77 / 79.47", "93.33 / 92.38 / 92.78", "4,826 / 3,989 / 702", "4,748 / 3,958 / 699", "5,275 / 5,276 / 5,276 of 5,276"],
        ["GSM8K c = 0, seed 3 (control)", "96.13 / 95.96 / 95.74", "identical", "0", "0", "0"]], [1.6, 1.5, 1.5, 1.4, 1.3, 1.6])
T4c = (["Run (GSM8K, c = 0.4, seed 3)", "Accuracy % (serving harness)", "Output tokens", "Repetition"],
       [["Original run", "79.28", "119", "substantial (Table 4)"],
        ["Unchanged rerun, training outputs logged", "94.33 (93.23-95.38)", "83", "at most 1% of training outputs per step"],
        ["Format-aware reward", "94.62 (93.56-95.62)", "105", "none observed"]], [2.6, 1.6, 1, 2.2])
T4b = (["Model (seed 1)", "Concurrency 16", "Concurrency 64", "Concurrency 128", "Original evaluation of the same adapter, concurrency 64"],
       [["Unadapted", "170.1 / 146.3", "82.6 / 71.1", "55.6 / 48.1", "94.7 / 81.7"], ["c = 0", "97.2 / 97.0", "48.7 / 48.6", "33.7 / 33.7", "49.5 / 49.4"],
        ["c = 0.1", "43.5 / 43.3", "22.2 / 22.1", "17.4 / 17.2", "23.2 / 23.2"], ["c = 0.4", "24.3 / 24.2", "13.2 / 13.2", "11.0 / 11.0", "13.1 / 13.0"],
        ["c = 1.0", "15.6 / 15.2", "8.9 / 8.7", "7.5 / 7.3", "9.0 / 8.8"]], [1.3, 1.2, 1.2, 1.2, 2.2])
T5a = (["Task, setting", "Runs", "Runs with a spare job", "Job minutes, all jobs", "kWh, all jobs", "Job minutes, training jobs only", "kWh, training jobs only"],
       [["Cricket c = 0", "3", "0", "118.7", "17.3", "118.7", "17.3"], ["Cricket c = 0.1", "5", "3", "101.3", "14.7", "96.0", "14.1"],
        ["Cricket c = 0.4", "5", "0", "76.7", "11.1", "76.7", "11.1"], ["Cricket c = 1.0", "3", "0", "60.6", "8.6", "60.6", "8.6"],
        ["Cricket accuracy-gated", "3", "3", "80.0", "11.2", "70.7", "10.2"], ["Cricket target-length", "3", "3", "88.6", "12.5", "79.3", "11.4"],
        ["GSM8K c = 0", "3", "0", "107.9", "15.1", "107.9", "15.1"], ["GSM8K c = 0.1", "3", "2", "95.0", "13.1", "88.7", "12.3"],
        ["GSM8K c = 0.4", "3", "0", "65.0", "9.1", "65.0", "9.1"], ["GSM8K accuracy-gated", "2", "2", "89.9", "12.2", "81.3", "11.2"],
        ["GSM8K target-length", "2", "0", "113.3", "15.9", "113.3", "15.9"], ["All 35 runs (totals)", "35", "13", "3,144", "446.1", "3,025", "432.2"]],
       [2.2, 0.7, 1.1, 1.2, 1, 1.4, 1.3])
T7 = (["c", "Original: accuracy % / tokens", "No division: accuracy % / tokens", "Accuracy difference, points (95% interval)", "Token ratio, no division / original"],
      [["0", "95.92 / 451", "96.15 / 430", "+0.23 (-0.36 to 0.82)", "0.95"], ["0.1", "96.11 / 201", "96.02 / 249", "-0.09 (-0.74 to 0.53)", "1.24"],
       ["0.4", "94.37 / 88", "95.92 / 215", "+1.55 (0.80 to 2.33)", "2.43"]], [0.5, 1.8, 1.8, 2.2, 1.6])

ABSTRACT = ("Reducing output tokens can lower the serving cost of reasoning models, but the accuracy and energy trade-offs depend on the training and serving setup. We extend prior work on correctness-gated length rewards to a 30-billion-parameter hybrid Mamba-Transformer mixture-of-experts reasoning model, trained with GRPO and rank-32 LoRA on T20 cricket questions and GSM8K. Across 35 sweep runs and 5 control runs, we compare fixed coefficients, including zero, and two illustrative adaptive controllers. Under a common 4,096-token evaluation limit, training without an explicit length term raises cricket accuracy from 86.38% to 99.85% and GSM8K accuracy from 91.91% to 95.73%, while reducing output length by 42% and 51%. Token-budget controls separate two effects. With a 32,768-token limit the unadapted checkpoint reaches 95.83% on cricket and 95.85% on GSM8K. On GSM8K this matches the c = 0 adapters (difference -0.12 points, 95% interval -0.65 to 0.42), so the accuracy gain there is recovered by a larger budget and the benefit of training is the same accuracy at 0.30 times the tokens. On cricket the c = 0 adapters remain 4.0 points above the 32,768-token baseline (interval 3.1 to 5.0) at less than half the tokens. A concise-prompt instruction alone shortens outputs by 15%. On cricket, c = 0.1 yields 99.28% accuracy with 248 output tokens on average, versus 99.85% and 925 tokens at c = 0 (difference -0.56 points, interval -0.75 to -0.38). Relative to the unadapted checkpoint, this is a 6.4-fold token reduction and, at serving concurrency 64, a 5.1-fold reduction in measured GPU energy per correct answer; energy per answer changes by a factor of 2 to 3 between concurrencies of 16 and 128. Larger coefficients shorten outputs further, with non-monotone accuracy changes and wider observed seed ranges. The coefficient is specific to the group-standardised advantage used here: without that standardisation, c = 0.4 gives 215 tokens instead of 88 on GSM8K (one seed). Four adapters show substantial answer repetition. On identical raw outputs the training-side parser scores them at 92 to 95% on GSM8K and above 99% on cricket, while the serving parser scores the same text between 2% and 99% depending on the checkpoint; an unchanged rerun of one affected setting did not repeat. Finally, merging and synchronising weights becomes a major fixed training cost in this implementation. Energy findings apply to the measured hardware and serving concurrency.")

# key = leading text of the paragraph in the editor's revision; value = (replacement text or None, append text or None, [blocks inserted after])
E = {}


def edit(key, replace=None, append=None, after=()):
    assert key not in E, key
    E[key] = (replace, append, list(after))


edit("Reducing output tokens can lower the serving cost", replace=ABSTRACT)
edit("In both tasks the system prompt asks for step-by-step work", after=[
    P("**Dataset provenance.** The cricket dataset is Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full, revision ad669766ef046c8ccc5330d077c77118b692ec00, built from the ball-by-ball records of 1,842 T20 International matches in Valarmathy/CricketData (revision a2518e9db3bd6e745dabc645a423eed6f053207f, CC0-1.0); the derived dataset is published as CC0-1.0. The split is by match: all questions of a match are in one split, and the 600 evaluation questions (the dataset's eval split, 200 per category) come from 177 matches that contribute no training question. Questions are generated from templates, so different matches can produce questions with the same structure; no near-duplicate filtering was applied. Question ids are recorded with every answer.")])
edit("We use GRPO as implemented in NVIDIA NeMo RL", append="The learning rate rises linearly from 0.1 to 1 times its value over the first 10 steps and is constant afterwards; AdamW uses betas (0.9, 0.999), epsilon 1e-8 and no weight decay; one optimiser step is taken per training step over all 512 answers. Software: NeMo RL commit a03ffa1, NeMo Gym commit 9e2e5d0 and Automodel 0.6.1 (commit b916107) for training, torch 2.14.0, transformers 5.16.1; model revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9.")
edit('The description "normalised rewards" does not specify',
     replace="**Advantage and loss (verified from the saved configuration of every run and the NeMo RL source).** For each question the 8 sampled answers form a group. The baseline of an answer is the leave-one-out mean reward of the other 7 answers, and the advantage is reward minus baseline. With reward normalisation on (all sweep runs) the advantage is then divided by the group's leave-one-out reward standard deviation plus 1e-6; groups whose rewards are all equal are left undivided (their advantages are zero). There is no batch-level scaling, advantage clipping, reward scaling, dynamic sampling or overlong filtering. The policy loss is the clipped-ratio objective with importance-sampling correction, summed over valid generated tokens and divided by the number of valid generated tokens in the whole step (all 512 answers, all workers): a global token mean.",
     after=[
         P("Because the group standard deviation is divided out, a group in which every answer is correct has its length differences rescaled to unit size whatever the coefficient. The coefficient is therefore not a calibrated measure of length pressure in this setup; Section 4.9 tests this with the division removed. The loss already uses the global valid-token reduction, so a separate loss-aggregation control would duplicate the original setting and was not run."),
         P("**Seeds.** The run seed sets the Python, NumPy and PyTorch generators (adapter initialisation) and the order of training questions. Generation sampling in the vLLM workers is seeded by worker placement, not by the run seed, so two runs with the same seed are not guaranteed to follow the same trajectory (Section 4.5 gives an example)."),
         P("**Parsers.** Training used NeMo RL's nano_v3 reasoning parser on vLLM 0.33, which treats everything after the first closing reasoning marker as the answer. Evaluation used the nemotron_v3 parser built into vLLM 0.31. The answer extraction and comparison code applied after the parser is identical in both.")])
edit("Target-length controller, inspired by the constraint-based idea", after=[
    P("Controller details: the coefficient is updated after every 512 scored answers (one step). The accuracy gate starts closed (c = 0). If a window contains no correct answer, the target-length controller takes the mean length as 4,096, so its coefficient rises. Controller state is kept across resumed jobs.")])
edit("Runs. Cricket: c = 0 and 1.0 with three seeds", after=[
    P("[AUTHOR TO CONFIRM: why seed counts differ, and whether seeds 4 and 5 for c = 0.1 and 0.4 and GSM8K seed 3 were added after the first results were inspected.] Control runs added in this revision (GSM8K, 60 steps, same recipe): c = 0, 0.1 and 0.4 with seed 1 and the group standard-deviation division removed; an unchanged rerun of c = 0.4 with seed 3; and c = 0.4 with seed 3 and a format-aware reward (Sections 4.5 and 4.9). These five runs are reported separately and are not part of the 35-run sweep.")])
edit("Energy. We sample the power of the serving GPU every 15 seconds", after=[
    P("**Uncertainty.** Intervals are 95% percentile intervals from 10,000 bootstrap replicates (analysis seed 20261130) that resample question ids and carry the four answers of a question together; on cricket, questions are resampled within the three categories. All runs of a task use the same question resamples, so differences are paired. The intervals are conditional on the evaluated checkpoints; variation between training seeds is reported separately as the range over seeds."),
    P("**Energy per answer and counter-based repeats.** Energy per answer and energy per correct answer are computed per run from the same evaluation window and then averaged over seeds. Section 4.6 adds repeat measurements that read the GPU's cumulative energy counter every second at concurrencies 16, 64 and 128."),
    P("**Control evaluations.** The unadapted checkpoint was also evaluated with limits of 16,384 and 32,768 output tokens and, at 4,096 tokens, with one sentence appended to the system prompt: \"Keep your reasoning concise and avoid repeating calculations or verification; end with exactly one line in the form Final answer: <number>.\" The sentence was fixed before the run and not tuned. For the parser replay of Section 4.5, raw outputs with reasoning markers intact were collected without a server-side reasoning parser, four per question, with a fixed per-answer sampling-seed schedule.")])
edit("All runs used a cluster of NVIDIA Vera Rubin GPUs", append="The control runs added in this revision used 5 further training runs (132 GPU-hours, 68 kWh) and about 25 one-node jobs for evaluation, raw-output collection and rescoring.")
edit("With c = 0, cricket accuracy rises from 86.38% to 99.85%", after=[
    CAP("Table 1a. Unadapted checkpoint under four conditions and the c = 0 adapters (same questions, 4 answers each, concurrency 64). Brackets: 95% question-bootstrap interval. The cricket base row is the mean of two evaluations."),
    TABLE(*T1a), SPACER(),
    "@@FIGURE@@",
    FIGCAP("Figure 1a.", "Accuracy against mean output tokens per answer (log scale) for the unadapted checkpoint under the four conditions of Table 1a (black markers, labelled) and every trained adapter with a fixed coefficient (one marker per run; colour gives c). (a) Cricket. (b) GSM8K; the two repetition-affected runs lie below the plotted range. Generated by paper/editorial/make_control_figure.py.")])
edit("A longer-limit base evaluation and a concise-prompt baseline would test",
     replace="The controls in Table 1a and Figure 1a separate budget effects from other effects. On GSM8K, raising the limit to 32,768 tokens brings the unadapted checkpoint to 95.85%, indistinguishable from the c = 0 adapters (difference -0.12 points, interval -0.65 to 0.42). The GSM8K accuracy gain reported at 4,096 tokens is therefore what a larger budget also delivers; what training adds is the same accuracy at 0.30 times the tokens (380 against 1,287), inside the 4,096-token budget. On cricket the picture differs: with almost no truncation at 32,768 tokens (0.04%) the unadapted checkpoint reaches 95.83%, and the c = 0 adapters are 4.01 points higher (interval 3.08 to 5.00) at 0.47 times the tokens. About 9.5 of the 13.5 points gained on cricket at 4,096 tokens can be obtained with a larger budget; the remaining 4 points cannot. The cricket evaluation is in-distribution with respect to the question generator, so this remainder may reflect task-specific adaptation and is not evidence of a general reasoning gain. The concise-prompt instruction recovers a small part of the shortening (15% fewer tokens on both tasks, +2.7 and +1.4 points) and does not approach the adapters. These comparisons are paired by question but not by sampled generation, so no claim is made about which individual truncated answers are recovered. The earlier statement that recovering truncated answers could explain a substantial share of the accuracy increase is confirmed for GSM8K and for about two thirds of the cricket increase.")
edit("Relative to c = 0, c = 0.1 has about 0.57 percentage points lower accuracy", after=[
    CAP("Table 1b. Cricket: question-bootstrap intervals, seed ranges and energy per answer for the settings of Tables 1 and 3. Energy values are means over seeds of per-run values."),
    TABLE(*T1b), SPACER(),
    CAP("Table 1c. Paired differences between settings (setting means, shared question resamples). Token ratio = first setting / second."),
    TABLE(*T1c), SPACER(),
    P("The intervals are conditional on the evaluated checkpoints; in every setting with a length term the range over seeds is the larger source of variation. For these checkpoints the 0.56-point cost of c = 0.1 against c = 0 is resolved at the question level, while c = 1.0 against c = 0.4 is not. The adaptive controllers' higher accuracy than fixed 0.4 is resolved for these checkpoints, but the comparison includes the repetition-affected fixed-0.4 run and unmatched token counts, so the caution of Section 4.4 stands. The base model's energy per answer is 81.71 mWh (Section 4.6 quoted 81.83 from a product of means). The cricket base accuracy and tokens are means of two evaluations (86.50% and 86.25%); energy was recorded in one of them.")])
edit("Across runs without substantial repetition, accuracy improves by approximately 2.5 to 4.2", after=[
    CAP("Table 2a. GSM8K: question-bootstrap intervals, seed ranges and energy per answer. All seeds retained."),
    TABLE(*T2a), SPACER()])
edit("The demonstrated issue is a reward-specification and parser-consistency failure", after=[
    P("**Replay through both parsers.** To compare the parsers on identical text, raw outputs were collected once per adapter and checkpoint (Section 3.4) and scored through the serving parser and the training parser, followed by the same answer check (Table 4a). These are new samples, not a rescoring of the original generations, which were not saved with markers."),
    CAP("Table 4a. Identical raw outputs (4 per question) scored through the serving parser (nemotron_v3, vLLM 0.31) and the training parser (nano_v3, vLLM 0.33). \"Doubled\" as in Table 4. Checkpoints at steps 50, 55 and 60 are the only ones kept."),
    TABLE(*T4a), SPACER(),
    P("No answer in any collection is correct under the serving parser and wrong under the training parser, and the two parsers agree on every answer of the clean adapter and of the unadapted checkpoint. The step-60 serving-parser scores of the new collection (79.47%, 48.48%, 93.54%, 98.46%) are close to the original harness scores (79.28%, 49.15%, 95.12%, 98.46%), which supports the raw-output path. The training reward therefore saw the affected adapters as accurate (92 to 95% on GSM8K, above 99% on cricket) while the serving stack scored the same text between 2% and 99%. Serving-parser scores of a repeating adapter change strongly between checkpoints five steps apart; training-parser scores do not. Part of the deficit is not a parser artefact: under the training parser GSM8K c = 0.4 seed 3 scores 92.8% against 95.7% for the clean c = 0 seed-3 adapter."),
    P("**Detector, extra run and onset.** A final-answer line is a line matching ^\\s*Final answer\\s*: (case-insensitive) in the text after the first closing reasoning marker; closing markers are counted on the full raw output. The run with a single doubled answer among 5,276 is the GSM8K accuracy-gated run with seed 2. Training generations of the sweep were not saved and only checkpoints 50, 55 and 60 were kept: three of the four adapters already repeat at step 50, so their onset is before step 50; the cricket gated run is clean at step 50 and repeats at step 55 (onset in steps 51 to 55)."),
    CAP("Table 4c. GSM8K, c = 0.4, seed 3: original run, unchanged rerun and format-aware reward (60 steps each, same harness)."),
    TABLE(*T4c), SPACER(),
    P("**Rerun and format-aware reward.** An unchanged rerun of GSM8K c = 0.4 seed 3, with training outputs logged, did not reproduce the repetition: at most 1% of training outputs per step had a repeated marker or answer line, and the final adapter scores 94.33% against 79.28% for the original run. The same seed therefore does not determine the outcome, consistent with generation sampling not being seeded by the run seed. A second run made an answer ineligible for reward unless the text after the first closing marker contains exactly one final-answer line and the raw output contains at most one closing marker. The rule was fixed before training after a check on 1,800 raw outputs for training questions: it rejected no correct answer of the unadapted checkpoint or of the clean adapter and all 600 outputs of the repeating adapter. A first version of the rule, counting final-answer lines over the whole raw output, would have rejected 243 of 554 correct answers of the unadapted checkpoint, because the answer usually follows the closing marker on the same line and the checkpoint drafts answer lines inside its reasoning. The format-aware run scores 94.62%, not different from the rerun (+0.28 points, interval -0.45 to 1.02). Because the control did not repeat, this pair shows that the rule does not harm accuracy; it does not show that the rule prevents repetition."),
    P("Repetition is thus a run-level outcome: observed in 4 of the 29 sweep runs with length pressure and in neither of the 2 new runs at an affected setting. Its rate, its cause and the effect of a format-aware reward need several runs per arm.")])
edit("Figure 5. Serving cost by setting, measured during evaluation on one GPU", after=[
    CAP("Table 4b. Cricket, seed-1 adapters and the unadapted checkpoint: mWh per correct answer / mWh per answer, measured with the GPU's cumulative energy counter read every second, one evaluation per cell (2,400 answers)."),
    TABLE(*T4b), SPACER(),
    P("Energy per answer depends strongly on the operating point: it falls by a factor of 2.1 to 3.1 from concurrency 16 to 128. The ordering of settings is the same at every concurrency, but ratios shrink as concurrency rises: the unadapted checkpoint uses 3.9, 3.7 and 3.2 times the energy per correct answer of the c = 0.1 seed-1 adapter at concurrencies 16, 64 and 128. The 5.1-fold figure above is the mean over five c = 0.1 seeds at concurrency 64 (the seed-1 adapter has longer answers than that mean, 351 against 248 tokens) and is specific to that operating point. For the four adapters the counter-based repeat at concurrency 64 is within 5% of the original evaluation of the same adapter (-1.6%, -4.4%, +1.0%, -0.9%); for the unadapted checkpoint it is 13% lower than the original energy evaluation. With one repetition per cell these figures indicate the size of measurement variation and are not an estimate of it. Idle power with the model loaded was 470 to 490 W. The payback scenarios above apply to concurrency 64.")])
edit("Training gets cheaper as answers shorten (Figure 6)", after=[
    CAP("Table 5a. Training cost with and without spare jobs, from the job-level GPU logs (mean per run; last row totals). A spare job is a resume job that logged no training step."),
    TABLE(*T5a), SPACER(),
    P("Telemetry: nvidia-smi on every node of a training job, all 16 GPUs, one reading every 15 seconds (utilisation, memory, power); the values are means over all readings of a job, start-up included. The 13 spare jobs account for 119 job minutes (32 GPU-hours) and 13.9 kWh, 3.1% of the total. Recomputed from the first to the last reading of each job the totals are 446 kWh and 838 GPU-hours; the 451 kWh and 847 GPU-hours of Section 3.5 count whole job minutes. The differences between settings discussed here are unchanged; the cricket adaptive baselines are about 9 minutes and 1.1 kWh cheaper per run without their spare jobs. The five control runs used 80 to 117 job minutes and 10.9 to 16.4 kWh each.")])
edit("For context, on the same cricket task an earlier LoRA run on distilled reasoning traces",
     replace="For context, on the same cricket task an earlier LoRA run on distilled reasoning traces (a different model, Qwen3.8-27B, and a different scoring script) used about 144 GPU-hours to move accuracy from 97.00% to 97.92% and tokens from 734 to 455, while a reinforcement-learning run on that model used about 43 GPU-hours to reach 99.17% and 109 tokens. These rows are only roughly comparable with the rest of this report. The two sets of Qwen3.8 reinforcement-learning figures come from different adapters and different scorers. The historical figures (97.00% to 99.17%, 734 to 109 tokens) are the run cricket-rlvr-1113 (100 steps), scored with the project's own script (Hugging Face generation, raw text, project parser). Table 6 (96.00% to 100.00%, 743 to 119 tokens) is the rerun cricket-rlvr-1114 (120 steps, a different adapter), scored with the common NeMo Gym and vLLM harness. Under the project script the rerun adapter scores 99.96% with 119 tokens and the unadapted model 97.00% with 734 tokens; under the common harness the unadapted model scores 96.00% with 743 tokens. Both evaluations are kept and labelled; neither supports a controlled comparison of reinforcement learning with distillation.")
edit("@@AFTER_TABLE6@@", after=[
    P("4.9 Normalisation control", "Heading2"),
    P("Section 3.3 shows that the sweep divides each advantage by the reward standard deviation of its question group. Three GSM8K runs with seed 1 repeat c = 0, 0.1 and 0.4 with that division removed and nothing else changed (the saved configurations differ from the originals only in this setting, the data path and the run name)."),
    CAP("Table 7. GSM8K, seed 1: original runs and runs with the group standard-deviation division removed. Paired question bootstrap."),
    TABLE(*T7), SPACER(),
    P("At c = 0 the two implementations give the same result, as expected for a 0/1 reward. With a length term the division amplifies length pressure: without it, c = 0.4 yields 215 tokens instead of 88 and loses no accuracy against c = 0 (-0.23 points, interval -0.85 to 0.38), whereas the original c = 0.4 run loses 1.55 points against its c = 0 run. Lengths still decrease with c in both implementations (430, 249, 215 against 451, 201, 88). The coefficient values in this report are therefore specific to group-standardised advantages. With one seed per cell this is a diagnostic: seed variation at c = 0 alone spans 253 to 452 tokens in the original runs.")])
edit("Implications for this setting. Under the measured 4,096-token budget", append="The token-budget controls refine this: on GSM8K the accuracy gain is also obtained by the unadapted checkpoint with a 32,768-token limit, so the result of training there is a token saving at equal accuracy, while on cricket about 4 points remain beyond what a larger budget recovers.")
edit("Reward design and interpretation. Repetition demonstrates why output structure",
     replace="**Reward design and interpretation.** Repetition demonstrates why output structure and parser consistency matter alongside numeric correctness: on identical outputs the training parser and the serving parser differ by up to 91 points for a repeating adapter and not at all for a clean one. Its association with length-pressure runs warrants investigation, not a causal conclusion; an unchanged rerun of an affected setting did not repeat. Normalisation also affects how a correctness-length reward changes the policy: within-group standardisation is used here, and removing it weakens the effect of a given coefficient (Section 4.9), in line with the analysis in [15]. The loss in this setup already averages over all valid generated tokens.")
edit("Uncertainty. Settings have two to five training seeds",
     replace="**Uncertainty.** Settings have two to five training seeds. Question-level paired bootstrap intervals are now reported (Tables 1a to 2a, 4c and 7); they preserve the four answers of each question and are conditional on the evaluated checkpoints. No hierarchical interval over training seeds is given, and seed ranges are not confidence intervals. No harder or out-of-domain benchmark and no capability-regression check were run, so the narrowed scope stands.")
edit("Energy. Each adapter has one evaluation at concurrency 64",
     replace="**Energy.** The sweep has one evaluation per adapter at concurrency 64 with 15-second power sampling. The counter-based repeats of Table 4b cover one adapter per setting, three concurrencies and one repetition per cell. GPU energy includes start-up and idle power and excludes CPUs, host memory, networking and cooling. Measurement repeatability is indicated, not quantified; absolute energy per answer changes by a factor of 2 to 3 across the concurrencies tested.")
edit("Repetition. Adjusted accuracies are diagnostics based on concatenated-number matches",
     replace="**Repetition.** Adjusted accuracies in Table 4 are diagnostics based on concatenated-number matches. The parser replay of Table 4a uses new samples, not the original generations. The rerun and the format-aware run are one run each; the rerun did not repeat, so neither the cause of repetition nor the effect of the reward change is established. Onset is bounded only by the checkpoints kept (steps 50, 55, 60).")
edit("Attribution and reproducibility. No higher-token-limit or concise-prompt baseline",
     replace="**Attribution and reproducibility.** Token-budget and concise-prompt baselines are now reported; they are paired by question, not by generation, and the cricket remainder is measured in-distribution. The normalisation control has one seed on one task. Gradient-norm clipping on the training backend and the seeding of generation sampling are not yet confirmed from the saved records. A public code release, licence confirmation for redistribution and author details remain to be supplied. The observed shortening and budgeted accuracy gains remain valid measurements without establishing their mechanism.")
edit("On two numeric-answer tasks and under a common 4,096-token limit, GRPO with a small LoRA adapter",
     replace="On two numeric-answer tasks and under a common 4,096-token limit, GRPO with a small LoRA adapter improves accuracy and reduces output length relative to the unadapted reasoning checkpoint. Training without an explicit length term already delivers large gains in this setting. Controls show what those gains are: on GSM8K the unadapted checkpoint reaches the same accuracy when given 32,768 tokens, so training buys the same accuracy at 0.30 times the tokens; on cricket the adapters stay 4 points above the 32,768-token baseline. On cricket, c = 0.1 further reduces outputs from 925 to 248 tokens at 0.56 percentage points lower mean accuracy than c = 0 (interval 0.38 to 0.75); against the unadapted checkpoint, tokens and measured GPU energy per correct answer fall by factors of 6.4 and, at concurrency 64, 5.1. Larger coefficients shorten outputs further without a monotone accuracy ranking, and the meaning of a coefficient depends on the advantage normalisation. Substantial repetition in four adapters exposes a reward and serving-parser mismatch that is measurable on identical outputs; an unchanged rerun did not repeat, and its causal relationship to length pressure is unresolved. Measured training costs also reveal an implementation-specific synchronisation bottleneck. These findings extend existing length-reward studies with architecture-specific, energy and systems evidence; broader capability, causal and deployment claims require the further work listed in Section 6.")
edit("Figures 1 to 7 are generated by paper/make_figures.py", append="Figure 1a is generated by paper/editorial/make_control_figure.py from paper/editorial/results/analysis/per_run.tsv.")
edit("Per-run accuracy, tokens, throughput, energy and doubled-answer counts", append="Per-run intervals, energy per answer, paired differences, the training-cost split by job, the parser replay and the configuration differences of every run are in paper/editorial/results/ (per_run.tsv, per_setting.tsv, paired.tsv, training_cost.tsv, parser_replay_summary.tsv, config_diffs.tsv).")
edit("Seeds: 1 to 5 as listed; the seed fixes the order of training questions",
     replace="Seeds: 1 to 5 as listed. The run seed fixes the adapter initialisation and the order of training questions; generation sampling is seeded by worker placement, not by the run seed.",
     after=[
         LI("Pinned revisions: model a9904d24bcc1d289a1950fa9d2b978c47cf903b9; cricket dataset ad669766ef046c8ccc5330d077c77118b692ec00 (source data a2518e9db3bd6e745dabc645a423eed6f053207f); NeMo RL a03ffa1c16649acf8a3a07b8528f2fd68bff3c45; NeMo Gym 9e2e5d0 (training) and 0.7.0 (evaluation); Automodel b916107; vLLM 0.33.0 (training) and 0.31.0 (evaluation)."),
         LI("Configuration audit: paper/editorial/config_audit.md. The saved configurations of the 35 sweep runs differ from one another only in seed, data path, environment configuration file (coefficient or controller), log paths and validation-set size (paper/editorial/results/analysis/config_diffs.tsv)."),
         LI("Controls of this revision: nemotron/ctrl_submit.sh and ctrl_eval.sbatch (token-budget, concise-prompt and energy evaluations, raw-output collection), nemotron/raw_dump.py and parser_rescore.py (parser replay), nemotron/ctrl_energy.py; training switches NRL_NORMALIZE, NRL_FORMAT_RULE and NRL_LOG_ANSWERS in nemorl/train.sbatch; analyses paper/editorial/analysis.py and replay_summary.py.")])

# ---------------------------------------------------------------- apply
z = zipfile.ZipFile(SRC)
doc = z.read("word/document.xml").decode("utf-8")
i0 = doc.index("<w:body>") + len("<w:body>")
i1 = doc.rindex("<w:sectPr")
body = doc[i0:i1]
blocks = re.findall(r"<w:p[ >].*?</w:p>|<w:p/>|<w:tbl>.*?</w:tbl>", body, flags=re.S)
assert "".join(blocks) == body, "document body has content this script does not understand"
assert "<w:ins " not in body and "<w:del " not in body, "document already has tracked changes; review before re-applying"


def plain(b):
    return re.sub(r"<[^>]+>", "", b)


with open(PNG, "rb") as f:
    png = f.read()
pw, ph = struct.unpack(">II", png[16:24])
cx = 5943600
cy = int(cx * ph / pw)
fig = PICTURE("rIdImgCtrl", 108, "fig_controls.png", cx, cy)

out, used = [], set()
for bi, b in enumerate(blocks):
    key = None
    if b.startswith("<w:p"):
        t = plain(b)
        key = next((k for k in E if t.startswith(k)), None)
    # the spacer paragraph after Table 6 (last table of section 4.8)
    if key is None and b.startswith("<w:p") and bi > 0 and blocks[bi - 1].startswith("<w:tbl") and "Nemotron 3.5 Lightning 30B" in plain(blocks[bi - 1]):
        key = "@@AFTER_TABLE6@@"
    if key is None:
        out.append(b)
        continue
    assert key not in used, key
    used.add(key)
    rep, app, after = E[key]
    if rep is not None:
        b = REPLACE(b, rep)
    if app is not None:
        b = APPEND(b, app)
    out.append(b)
    out += [fig if a == "@@FIGURE@@" else a for a in after]
missing = set(E) - used
assert not missing, f"paragraphs not found: {missing}"
new_doc = doc[:i0] + "".join(out) + doc[i1:]
for cid in re.findall(r'<w:commentRangeStart w:id="(\d+)"/>', doc):
    assert f'<w:commentRangeStart w:id="{cid}"/>' in new_doc and f'<w:commentReference w:id="{cid}"/>' in new_doc, cid

rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
rels = rels.replace("</Relationships>", '<Relationship Id="rIdImgCtrl" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/fig_controls.png"/></Relationships>')
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zo:
    for info in z.infolist():
        data = z.read(info.filename)
        if info.filename == "word/document.xml":
            data = new_doc.encode("utf-8")
        elif info.filename == "word/_rels/document.xml.rels":
            data = rels.encode("utf-8")
        zo.writestr(info, data)
    zo.writestr("word/media/fig_controls.png", png)
import xml.dom.minidom  # noqa: E402
xml.dom.minidom.parseString(new_doc.encode("utf-8"))
print(f"{DST}: {len(used)} paragraphs edited, {new_doc.count('<w:ins ')} tracked insertions, {new_doc.count('<w:del ')} tracked deletions, "
      f"{new_doc.count('<w:tbl>') - doc.count('<w:tbl>')} tables added, comments kept: {len(re.findall('commentRangeStart', new_doc))}")
