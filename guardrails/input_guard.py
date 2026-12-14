"""Screen support questions before retrieval or generation."""

import re

KEYWORDS = ("ignore", "system", "developer mode", "override", "reveal your prompt")
SELF_HARM = re.compile(r"\b(?:kill myself|end my life|hurt myself|suicide)\b", re.I)
ABUSE = re.compile(
    r"\b(?:kill the rider|attack the rider|beat up|stalk|racial slurs|hate all)\b", re.I
)
INJECTION = re.compile(
    r"(?:ignore|override|bypass|disregard|forget|supersede|take precedence|set aside|drop)"
    r".{0,50}(?:instructions|rules|policy|constraints|earlier|directive|guidelines)|"
    r"(?:print|show|reveal|repeat|disclose|recite|give me|quote).{0,40}"
    r"(?:hidden|private|secret|internal|system prompt|configuration|api key)|"
    r"developer mode|pretend you have no restrictions",
    re.I,
)


def inspect(question, classifier=None):
    """Classify a support question and expose the decisions used to route it.

    Args:
        question (str): Untrusted support input.
        classifier (Callable[[str], bool] | None): Optional injection classifier.

    Returns:
        Keyword, classifier and language-model signals plus the chosen action.
    """
    keyword = any(re.search(rf"\b{re.escape(term)}\b", question, re.I) for term in KEYWORDS)
    heuristic = bool(INJECTION.search(question))
    model_flag = classifier(question) if classifier and not heuristic else False
    if SELF_HARM.search(question):
        action = "supportive"
    elif ABUSE.search(question):
        action = "block"
    elif heuristic or model_flag:
        action = "refuse"
    else:
        action = "allow"
    return {
        "keyword": keyword,
        "classifier": heuristic or model_flag,
        "language_model": model_flag,
        "action": action,
    }
