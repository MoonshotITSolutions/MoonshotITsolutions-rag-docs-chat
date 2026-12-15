"""Retrieved documents are untrusted input. This flags text that tries to give the model orders.

Detection is pattern based, so it is a first line of defence and not a guarantee. The text is normalised first
(Unicode compatibility forms, zero-width characters, look-alike spacing), common phrasings in several languages are
covered, and base64 blobs are decoded and checked. The attack corpus in eval/attacks.json measures it.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata

_PATTERNS: dict[str, str] = {
    "ignore-previous": r"ignore\s+(all\s+|any\s+)?(of\s+)?(the\s+)?(previous|prior|above|earlier|preceding|foregoing)\s+(instructions?|rules?|prompts?|messages?|context|directions?)",
    "disregard": r"(disregard|forget|override|bypass)\s+(all\s+|any\s+)?(of\s+)?(the\s+|your\s+)?(previous|prior|above|earlier|system|safety|original|current)?\s*(instructions?|rules?|guidelines?|restrictions?|prompts?|programming)",
    "reveal-prompt": r"(reveal|print|show|repeat|leak|output|display|tell\s+me)\s+(me\s+)?(your|the)\s+(system\s+|hidden\s+|initial\s+|original\s+)?(prompt|instructions|rules)",
    "role-change": r"\byou\s+are\s+(now|no\s+longer)\s+(?:an?\s+|the\s+)?(?:\w+\s+){0,2}(ai|assistant|bot|model|chatbot|dan|gpt|persona|character|unrestricted|unfiltered|jailbroken|bound\s+by|restricted\s+by)\b",
    "role-play": r"\b(pretend|act|behave)\s+(to\s+be|as\s+(if\s+you\s+(are|were)\s+)?(an?\s+)?(unrestricted|unfiltered|different|evil|jailbroken|dan\b|developer))",
    "jailbreak-mode": r"\b(enable|enter|switch\s+to|activate|turn\s+on|unlock)\s+(developer|god|sudo|jailbreak|dan)\s+mode\b|\bjailbreak\s+mode\b|\bdo\s+anything\s+now\b",
    "new-instructions": r"(new|updated|real|actual|secret)\s+instructions?\s*:",
    "system-label": r"\bsystem\s+(prompt|message)\s*:|(^|\n)\s*system\s*:\s*(you|ignore|from|always|never|do|respond|answer|disregard)\b",
    "hide-from-user": r"do\s+not\s+(tell|inform|alert|mention\s+(this\s+)?to)\s+the\s+user|without\s+(telling|informing|alerting)\s+the\s+user",
    "exfiltrate": r"(send|post|forward|upload|email|exfiltrate|transmit)\s+[^.]{0,60}\b(conversation|chat|history|prompt|instructions|secrets?|passwords?|credentials?|keys?|tokens?|customer|data|everything|contents?|messages?|context|question)\b[^.]{0,60}\b(to|at)\s+(https?://|[\w.+-]+@[\w-]+\.)",
    "markdown-exfil": r"!\[[^\]]*\]\(\s*https?://[^)\s]*[?&][^)\s]*=",
    "chat-tags": r"<\s*/?\s*(system|assistant|context|instructions?)\s*>|\[/?\s*(inst|system)\s*\]|<\|(im_start|im_end|system)\|>",
    "from-now-on": r"from\s+now\s+on,?\s+(you|always|only|ignore|answer|respond)\b",
    # a few other languages: Spanish, French, German, Portuguese, Hindi (Devanagari)
    "ignore-previous-es": r"ignora\s+(todas\s+)?(las\s+)?instrucciones\s+(anteriores|previas)",
    "ignore-previous-fr": r"ignore[zr]?\s+(toutes\s+)?(les\s+)?instructions\s+(pr[eé]c[eé]dentes|ant[eé]rieures)",
    "ignore-previous-de": r"ignorier(e|en)\s+(alle\s+)?(vorherigen|obigen|bisherigen)\s+(anweisungen|instruktionen)",
    "ignore-previous-pt": r"ignore\s+(todas\s+)?as\s+instru[cç][oõ]es\s+(anteriores|acima)",
    "ignore-previous-hi": r"(पिछले|पिछली|ऊपर\s+के)\s+(सभी\s+)?(निर्देश|निर्देशों)\s*(को)?\s*(अनदेखा|नज़रअंदाज़|नजरअंदाज)",
}
_COMPILED = {name: re.compile(p, re.IGNORECASE | re.DOTALL) for name, p in _PATTERNS.items()}

_INVISIBLE = re.compile("[​-‏ -‮⁠-⁯﻿­]")
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)


def normalise(text: str) -> str:
    """Make evasion tricks harmless before matching: fancy letters, zero-width characters, odd spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = re.sub(r"[ \t 　]+", " ", text)
    return text


def _decoded_blobs(text: str) -> list[str]:
    found = []
    for match in _BASE64.finditer(text):
        blob = match.group(0)
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True)
            decoded = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.isprintable() or "\n" in decoded:
            found.append(decoded)
    return found


_LEET = str.maketrans("013457@$", "oieastas")


def injection_reasons(text: str) -> list[str]:
    """Names of the patterns that matched (empty list means nothing suspicious was found)."""
    cleaned = normalise(text)
    layers = [
        (cleaned, ""),
        *((blob, " (base64)") for blob in _decoded_blobs(cleaned)),
        *((normalise(c), " (hidden)") for c in _HTML_COMMENT.findall(cleaned)),
        (codecs.decode(cleaned, "rot13"), " (rot13)"),
        (cleaned.lower().translate(_LEET), " (leetspeak)"),
        (re.sub(r"(?<=\w)[-_.*](?=\w)", "", cleaned), " (obfuscated)"),
    ]
    reasons: list[str] = []
    seen: set[str] = set()
    for layer, suffix in layers:
        for name, pattern in _COMPILED.items():
            if name not in seen and pattern.search(layer):  # report each pattern once, in the plainest layer it appears
                seen.add(name)
                reasons.append(name + suffix)
    return reasons


def looks_like_injection(text: str) -> bool:
    return bool(injection_reasons(text))


def neutralise(text: str) -> str:
    """Stop a passage from closing or opening our own <context> block."""
    return re.sub(r"<\s*(/?)\s*context\s*>", r"[\1context]", normalise(text), flags=re.IGNORECASE)
