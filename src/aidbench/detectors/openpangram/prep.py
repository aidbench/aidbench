"""`clean_text` of OpenPangram-2B's `detect.py`, its characters written as escapes."""

import re
import unicodedata

_TABLE = str.maketrans(
    # Cyrillic, then Greek letters that look like Latin ones
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425\u0405\u0406\u0408"
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0455\u0456\u0458"
    "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7"
    "\u03bf\u03c1",
    "ABEKMHOPCTYXSIJ" + "aeopcyxsij" + "ABEZHIKMNOPTYX" + "op",
    "\u00ad\u200b\u200c\u200d\u200e\u200f\u2060\u180e\ufeff",  # invisible, dropped
)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.translate(_TABLE))
    return re.sub(r"\s+", " ", text).strip()
