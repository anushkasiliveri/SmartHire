"""Text cleaning utilities (NLP preprocessing step)."""
import re

# Small built-in stop-word list so the project has no NLTK download step.
STOP_WORDS = set("""a an the and or but if then else for of on in at to from by with without about as is are was
were be been being this that these those it its i me my we our you your he she they them their his her
have has had do does did will would can could should may might must not no nor so than too very just
also into over under again further once here there when where why how all any both each few more most
other some such only own same s t don now""".split())


def clean_text(text: str) -> str:
    """Lowercase, strip urls/emails/punctuation, keep tech tokens like c++, c#, node.js."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"(?<![a-z0-9])\.|\.(?![a-z0-9])", " ", text)  # drop stray dots
    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)
