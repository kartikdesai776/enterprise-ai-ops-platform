"""Tokenizer shared by keyword search and the hash embedder."""

import re

# Common words, plus words that appear in every policy and so carry no signal.
STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it me my of on or our the to "
    "we what when where which who why will with you your "
    "policy policies procedure company acme corp employee employees".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]
