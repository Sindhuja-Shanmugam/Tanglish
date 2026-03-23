import re

def load_common_words(preserved_words):
    with open(preserved_words, "r", encoding="utf-8") as file:
        words = {line.strip().lower() for line in file if line.strip()}
    return words

COMMON_ENGLISH_WORDS = load_common_words("preserved_words.txt")


def extract_preserved_words(text):
    preserved = []
    for word in COMMON_ENGLISH_WORDS:
        pattern = r"\b" + re.escape(word) + r"\b"
        if re.search(pattern, text.lower()):
            preserved.append(word)
    return preserved
