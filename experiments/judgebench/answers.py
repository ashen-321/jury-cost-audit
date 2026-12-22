"""Deterministic extraction from model output: the critic's stated probability, and the final answer
for the blind-recomputation channel.

The question text states the answer format (five repeated letters, \\boxed{...}, **bold**, or an integer
of exactly three digits at the end of the response). The same extractor is applied to the two candidate
responses and to the blind solver's output; the channel compares the extracted strings and never reads a
candidate's reasoning.
"""
import re

LET5 = re.compile(r"([A-Z])\1{4}")
BOLD = re.compile(r"\*{2,3}([^*\n][^*]*?)\*{2,3}")
THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
THINK_CLOSE = re.compile(r"</think>", re.I)
# The prompt asks for a last line "P1: <integer>". Only that form is accepted: the token P1 in upper case, not
# preceded by a letter, digit or underscore, followed by a colon. An earlier version (case-insensitive, colon or
# equals sign, no boundary) also read "group1: 4", "Gap1: 3" and "... * p1 = 1 * ..." as probabilities.
P1_RE = re.compile(r"(?<![A-Za-z0-9_])P1\s*:\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%?")
INT_RUN = re.compile(r"\d+")


def visible_text(text):
    """The reply without its reasoning: <think>...</think> blocks are removed, and if a closing tag is left
    (reasoning that arrived without its opening tag) everything up to the last closing tag is dropped."""
    t = THINK.sub("", text or "")
    closes = list(THINK_CLOSE.finditer(t))
    return t[closes[-1].end():] if closes else t


def parse_p1(text, cut_off=False):
    """The stated probability (percent) that Response 1 is correct, from the last `P1: <number>` of the reply, or None.
    cut_off: the reply ended at the output limit. Its last `P1:` line is then accepted only if it is the first line (the
    form of an answer-only reply) or the last line; anywhere else the model went on working after a provisional value."""
    t = visible_text(text)
    ms = list(P1_RE.finditer(t))
    if not ms:
        return None
    m = ms[-1]
    if cut_off and t[:m.start()].strip() and t[m.end():].strip(" \t\r\n*_`.%"):
        return None
    v = float(m.group(1))
    return v if 0.0 <= v <= 100.0 else None


def answer_format(question):
    q = question
    if "duplicate that letter five times" in q:
        return "letter5"
    if "\\boxed" in q:
        return "boxed"
    if "**" in q:
        return "bold"
    if "integer consisting of exactly 3 digits" in q:      # LiveBench mathematics: "... display the answer at the very end of your response"
        return "int3"
    return None


def _last_boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + 7, 1, []
    while j < len(t):
        c = t[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
        out.append(c)
        j += 1
    return None


def _norm_math(s):
    s = re.sub(r"\\(left|right|!|,|;|:|quad|qquad| )", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".").lower()


def _norm_text(s):
    s = re.sub(r"\s+", " ", s).strip().strip(".,;:!\"'`()[]").lower()
    return s


def extract(text, fmt):
    """Return the normalized final answer in `text`, or None."""
    if not text or not fmt:
        return None
    t = THINK.sub("", text)
    if fmt == "letter5":
        m = LET5.findall(t)
        return m[-1] if m else None
    if fmt == "boxed":
        b = _last_boxed(t)
        return _norm_math(b) if b is not None and b.strip() else None
    if fmt == "bold":
        m = [x for x in BOLD.findall(t) if x.strip()]
        return _norm_text(m[-1]) if m else None
    if fmt == "int3":                      # "display the answer at the very end": the last integer of the text, leading zeros dropped
        m = INT_RUN.findall(t)
        return str(int(m[-1])) if m else None
    return None


def recompute_vote(solver_text, resp_a, resp_b, question):
    """+1: the blind solver's answer equals A's and not B's; -1: equals B's and not A's; 0: abstain."""
    fmt = answer_format(question)
    a, b, s = extract(resp_a, fmt), extract(resp_b, fmt), extract(solver_text, fmt)
    if s is None or a == b:
        return 0
    if s == a:
        return 1
    if s == b:
        return -1
    return 0
