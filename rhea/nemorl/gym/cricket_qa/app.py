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
"""
import json
import os
import sys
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
        if self.config.penalty_mode != "static":
            self._observe(correct, min(out_tokens or 0, self.config.max_output_tokens))
        return CricketQAVerifyResponse(**body.model_dump(), reward=reward, correct=correct, finished=finished, pred=pred,
                                       output_tokens=out_tokens,
                                       reasoning_tokens=getattr(details, "reasoning_tokens", None))


if __name__ == "__main__":
    CricketQAResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = CricketQAResourcesServer.run_webserver()  # noqa: F401
