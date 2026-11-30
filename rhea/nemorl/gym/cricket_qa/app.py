"""NeMo Gym resources server for NeMo RL training: T20 cricket questions with exact numeric answers.

Same task and checker as rhea/nemotron/gym/cricket_qa/app.py (used for evaluation with nemo-gym 0.7.0), written for
the NeMo Gym version pinned by NeMo RL (classes live in nemo_gym.server_runtime there), with one addition: the reward
can carry the length term of rhea/rlvr.py, so NeMo RL optimises the same objective:

    reward = 1 - len_coef * output_tokens / max_output_tokens   if the answer is finished and correct, else 0

len_coef = 0 gives the plain 0/1 reward used for evaluation.

penalty_mode selects how the length coefficient is set (baselines for the static coefficient):
  static     : coefficient = len_coef for the whole run (default).
  gated      : accuracy-gated, in the style of Short-RL (arXiv 2505.12284) and AALC (arXiv 2506.20160): the coefficient
               is len_coef while the accuracy of the last `window` answers is at least acc_target, otherwise 0.
  lagrangian : adaptive, in the style of LEASH (ACL 2026): after every `window` answers the coefficient moves by
               lam_lr * (mean tokens of correct answers - target_len) / target_len, clipped to [0, lam_max]; it starts
               at len_coef. The coefficient rises while answers are longer than target_len and falls when shorter.
These are re-implementations of the published ideas inside this environment, not the authors' code.
The controller state and its history are written to state_file (one JSON document) so a resumed job continues it.

Added 2026-11-30 for the paper's editorial controls (both off by default, so earlier runs are unchanged):
  format_rule : reward 0 unless the answer part (after the first closing reasoning marker) has exactly one
                final-answer line and the whole raw output has at most one closing marker; otherwise the reward above.
                Counted before the project parser; final-answer line = regex FINAL_LINE below (case-insensitive).
                See format_counts() for why lines are counted in the answer part and how the rule was checked.
  answer_log  : append one JSON line per verified answer (training outputs, reward, counts) to this file. The step is
                inferred as answer index // 512 + 1 (generation is synchronous: one step = 512 answers).
"""
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, ClassVar, Optional

from pydantic import ConfigDict

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cricket_rules as Q  # noqa: E402


_STATE: dict = {}   # coefficient controller state of this server process (adaptive penalty modes only)
_LOG: dict = {}     # answer counter for answer_log
FINAL_LINE = re.compile(r"^\s*Final answer\s*:", re.M | re.I)


def _reasoning_text(resp) -> str:
    """Thinking text that the reasoning parser split off (reasoning output items of the response)."""
    parts = []
    for item in getattr(resp, "output", None) or []:
        if getattr(item, "type", None) != "reasoning":
            continue
        for seg in (getattr(item, "summary", None) or []) + (getattr(item, "content", None) or []):
            t = getattr(seg, "text", None)
            if t:
                parts.append(t)
    return "\n".join(parts)


def format_counts(reasoning: str, answer: str) -> tuple[int, int]:
    """(final-answer lines in the answer part, closing reasoning markers in the whole raw output).

    raw output = reasoning + "</think>" + answer (the answer part is everything after the FIRST closing marker).
    Final-answer lines are counted in the answer part only, with the closing marker treated as a line break: on the
    full raw text, "...</think>Final answer: 4" does not start a line, and models draft "Final answer:" lines while
    reasoning. Checked on 1,800 raw outputs for 300 GSM8K training questions before training (base, gsm8k-c0-s3,
    gsm8k-c0.4-s3): 0 correct answers rejected for base and c0-s3, all 600 repeated c0.4-s3 outputs rejected.
    """
    closed = bool(answer.strip())    # the parser produced an answer part only if it found a closing marker
    raw = reasoning + ("</think>" if closed else "") + answer
    return len(FINAL_LINE.findall(answer)), raw.count("</think>")


class CricketQAResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    len_coef: float = 0.0
    max_output_tokens: int = 4096
    penalty_mode: str = "static"      # static | gated | lagrangian
    window: int = 512                 # answers per controller update (one training step = 512 answers)
    acc_target: float = 0.95          # gated: accuracy needed for the length term to be on
    target_len: float = 256.0         # lagrangian: target mean output tokens of correct answers
    lam_lr: float = 0.02              # lagrangian: step size
    lam_max: float = 2.0
    state_file: str = ""
    format_rule: bool = False
    answer_log: str = ""


class CricketQAVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    qid: str
    qtype: str
    answer_kind: str
    gold: float


class CricketQAVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    correct: bool
    finished: bool
    pred: Optional[Any] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    evaluation_completed: bool = True


class CricketQAResourcesServer(SimpleResourcesServer):
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: CricketQAResourcesServerConfig
    def _controller(self) -> dict:
        """Coefficient controller, shared by all requests of this server process."""
        c = self.config
        if not _STATE:
            st = {"coef": 0.0 if c.penalty_mode == "gated" else c.len_coef, "n": 0, "correct": 0, "tok": 0,
                  "updates": 0, "history": []}
            if c.state_file and os.path.isfile(c.state_file):
                try:
                    old = json.load(open(c.state_file))
                    st.update({k: old[k] for k in ("coef", "updates", "history") if k in old})
                except (ValueError, OSError):
                    pass
            _STATE.update(st)
        return _STATE

    def _observe(self, correct: bool, out_tokens: int) -> None:
        c, st = self.config, self._controller()
        st["n"] += 1
        st["correct"] += int(correct)
        st["tok"] += out_tokens if correct else 0
        if st["n"] < c.window:
            return
        acc = st["correct"] / st["n"]
        mean_len = st["tok"] / st["correct"] if st["correct"] else float(c.max_output_tokens)
        if c.penalty_mode == "gated":
            st["coef"] = c.len_coef if acc >= c.acc_target else 0.0
        elif c.penalty_mode == "lagrangian":
            st["coef"] = min(c.lam_max, max(0.0, st["coef"] + c.lam_lr * (mean_len - c.target_len) / c.target_len))
        st["updates"] += 1
        st["history"].append([st["updates"], round(acc, 4), round(mean_len, 1), round(st["coef"], 4)])
        st["n"] = st["correct"] = st["tok"] = 0
        if c.state_file:
            try:
                tmp = f"{c.state_file}.tmp{os.getpid()}"
                with open(tmp, "w") as f:
                    json.dump({k: st[k] for k in ("coef", "updates", "history")}, f)
                os.replace(tmp, c.state_file)
            except OSError:
                pass

    async def verify(self, body: CricketQAVerifyRequest) -> CricketQAVerifyResponse:
        resp = body.response
        text = resp.output_text or ""
        finished = getattr(resp, "status", "completed") in (None, "completed") and getattr(resp, "incomplete_details", None) is None
        # The reasoning parser has already removed the thinking part; the project parser expects the closing marker.
        pred = Q.parse_answer("</think>" + text) if text.strip() else None
        correct = bool(finished and Q.is_correct(pred, body.gold, body.answer_kind))
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "output_tokens_details", None)
        out_tokens = getattr(usage, "output_tokens", None)
        reward = 0.0
        if correct:
            frac = min(out_tokens or 0, self.config.max_output_tokens) / self.config.max_output_tokens
            coef = self.config.len_coef if self.config.penalty_mode == "static" else self._controller()["coef"]
            reward = 1.0 - coef * frac
        n_final = n_close = None
        if self.config.format_rule or self.config.answer_log:
            reasoning = _reasoning_text(resp)
            n_final, n_close = format_counts(reasoning, text)
        eligible = not self.config.format_rule or (n_final == 1 and n_close <= 1)
        if not eligible:
            reward = 0.0
        if self.config.penalty_mode != "static":
            self._observe(correct, min(out_tokens or 0, self.config.max_output_tokens))
        if self.config.answer_log:
            try:
                if "n" not in _LOG:   # resumed job: continue the count of the existing log
                    _LOG["n"] = sum(1 for _ in open(self.config.answer_log)) if os.path.isfile(self.config.answer_log) else 0
                i = _LOG["n"]; _LOG["n"] += 1
                coef = self.config.len_coef if self.config.penalty_mode == "static" else self._controller()["coef"]
                with open(self.config.answer_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"i": i, "step": i // 512 + 1, "t": round(time.time(), 2), "qid": body.qid,
                                        "gold": body.gold, "pred": pred, "correct": correct, "finished": finished,
                                        "reward": reward, "coef": coef, "eligible": eligible, "out_tokens": out_tokens,
                                        "n_final": n_final, "n_close": n_close, "answer": text,
                                        "reasoning_chars": len(reasoning)}, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return CricketQAVerifyResponse(**body.model_dump(), reward=reward, correct=correct, finished=finished, pred=pred,
                                       output_tokens=out_tokens,
                                       reasoning_tokens=getattr(details, "reasoning_tokens", None))


if __name__ == "__main__":
    CricketQAResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = CricketQAResourcesServer.run_webserver()  # noqa: F401
