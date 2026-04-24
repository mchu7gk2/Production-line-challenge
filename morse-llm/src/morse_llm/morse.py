"""Morse code tables and text <-> symbol helpers.

Timing convention (dot unit = 1):
    dot            = 1
    dash           = 3
    intra-char gap = 1  (between dots/dashes inside one letter)
    inter-char gap = 3  (between letters inside a word)
    inter-word gap = 7  (between words)
"""

from __future__ import annotations

MORSE_TABLE: dict[str, str] = {
    "A": ".-",    "B": "-...",  "C": "-.-.",  "D": "-..",
    "E": ".",     "F": "..-.",  "G": "--.",   "H": "....",
    "I": "..",    "J": ".---",  "K": "-.-",   "L": ".-..",
    "M": "--",    "N": "-.",    "O": "---",   "P": ".--.",
    "Q": "--.-",  "R": ".-.",   "S": "...",   "T": "-",
    "U": "..-",   "V": "...-",  "W": ".--",   "X": "-..-",
    "Y": "-.--",  "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--",
    "4": "....-", "5": ".....", "6": "-....", "7": "--...",
    "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.",
    "=": "-...-",  "+": ".-.-.",  "-": "-....-", "'": ".----.",
    "(": "-.--.",  ")": "-.--.-", ":": "---...", ";": "-.-.-.",
    "@": ".--.-.", "!": "-.-.--", '"': ".-..-.",
}

# Prosigns — keyed as multi-letter sequences run together (no intra-char gap).
PROSIGN_TABLE: dict[str, str] = {
    "<AR>": ".-.-.",
    "<SK>": "...-.-",
    "<BT>": "-...-",
    "<KN>": "-.--.",
    "<AS>": ".-...",
    "<SN>": "...-.",
}

REVERSE_MORSE: dict[str, str] = {v: k for k, v in MORSE_TABLE.items()}


def text_to_symbols(text: str) -> list[str]:
    """Convert text to a list of symbols: '.', '-', ' ' (char gap), '/' (word gap).

    Unknown characters are dropped with a silent skip.
    """
    text = text.upper()
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == " ":
            # collapse runs of whitespace into one word gap
            out.append("/")
            while i + 1 < len(text) and text[i + 1] == " ":
                i += 1
            i += 1
            continue
        # prosign lookup
        if ch == "<":
            end = text.find(">", i)
            if end != -1:
                tag = text[i:end + 1]
                if tag in PROSIGN_TABLE:
                    for s in PROSIGN_TABLE[tag]:
                        out.append(s)
                    out.append(" ")  # treat as a "letter"
                    i = end + 1
                    continue
        if ch in MORSE_TABLE:
            for s in MORSE_TABLE[ch]:
                out.append(s)
            out.append(" ")  # char gap
        i += 1
    # strip trailing char-gap
    while out and out[-1] in (" ", "/"):
        out.pop()
    return out


def symbols_to_text(symbols: list[str]) -> str:
    """Decode a symbol stream (dots, dashes, ' ', '/') back to text.

    Unknown letter codes are rendered as '?'.
    """
    # Split on word boundaries first, then letter boundaries.
    # Normalise: make sure there is exactly one space between letters.
    buf = []
    cur = []

    def flush_letter():
        if not cur:
            return
        code = "".join(cur)
        buf.append(REVERSE_MORSE.get(code, "?"))
        cur.clear()

    for s in symbols:
        if s == ".":
            cur.append(".")
        elif s == "-":
            cur.append("-")
        elif s == " ":
            flush_letter()
        elif s == "/":
            flush_letter()
            buf.append(" ")
    flush_letter()
    # collapse runs of space
    out = "".join(buf)
    while "  " in out:
        out = out.replace("  ", " ")
    return out.strip()


def wpm_to_dot_seconds(wpm: float) -> float:
    """PARIS standard: 50 dot-units per word at 1 WPM."""
    return 1.2 / wpm
