"""Key-code normalisation and a physical (US ANSI QWERTY) keyboard layout.

All key codes are mapped into one id space based on JavaScript ``keyCode``
values (what browser-collected datasets such as Aalto 136M record), so models
trained on one dataset can read another. ASCII-character codes (as some
datasets store them) are converted to the key that produces the character.

Id space (uint8 on disk, int64 in tensors):
  0          padding
  1..254     key ids (JS keyCode semantics)
  255        unknown key
  256        MASK (key dropout / pre-training) - only ever appears in tensors
"""

from __future__ import annotations

import numpy as np

PAD_ID = 0
UNK_ID = 255
MASK_ID = 256
VOCAB_SIZE = 257

SHIFT, CTRL, ALT, META_L, META_R, CONTEXT = 16, 17, 18, 91, 92, 93
MODIFIER_IDS = np.array([SHIFT, CTRL, ALT, META_L, META_R], dtype=np.int64)
BACKSPACE_IDS = np.array([8, 46], dtype=np.int64)  # Backspace, Delete

# (keyCode, x in key units, row y)
_ROWS: list[list[tuple[int, float]]] = [
    # row 0: number row
    [(192, 0.0), (49, 1.0), (50, 2.0), (51, 3.0), (52, 4.0), (53, 5.0), (54, 6.0), (55, 7.0),
     (56, 8.0), (57, 9.0), (48, 10.0), (189, 11.0), (187, 12.0), (8, 13.5)],
    # row 1: QWERTY row
    [(9, 0.25), (81, 1.5), (87, 2.5), (69, 3.5), (82, 4.5), (84, 5.5), (89, 6.5), (85, 7.5),
     (73, 8.5), (79, 9.5), (80, 10.5), (219, 11.5), (221, 12.5), (220, 13.75)],
    # row 2: home row
    [(20, 0.4), (65, 1.75), (83, 2.75), (68, 3.75), (70, 4.75), (71, 5.75), (72, 6.75),
     (74, 7.75), (75, 8.75), (76, 9.75), (186, 10.75), (222, 11.75), (13, 13.4)],
    # row 3: bottom letter row
    [(16, 0.6), (90, 2.25), (88, 3.25), (67, 4.25), (86, 5.25), (66, 6.25), (78, 7.25),
     (77, 8.25), (188, 9.25), (190, 10.25), (191, 11.25)],
    # row 4: modifiers + space
    [(17, 0.5), (91, 1.6), (18, 2.6), (32, 6.75), (92, 10.5), (93, 11.5)],
]
# left/right hand split per row (x coordinate) for touch typists
_HAND_SPLIT = {0: 6.5, 1: 6.0, 2: 6.25, 3: 6.75, 4: 6.75}
_THUMB_OR_MOD = {16, 17, 18, 32, 91, 92, 93}

_EXTRA: list[tuple[int, float, float]] = [
    # navigation / arrows (right hand)
    (45, 15.0, 0.0), (36, 16.0, 0.0), (33, 17.0, 0.0), (46, 15.0, 1.0), (35, 16.0, 1.0),
    (34, 17.0, 1.0), (38, 16.0, 3.0), (37, 15.0, 4.0), (40, 16.0, 4.0), (39, 17.0, 4.0),
    # numpad
    (144, 19.0, 0.0), (111, 20.0, 0.0), (106, 21.0, 0.0), (109, 22.0, 0.0),
    (103, 19.0, 1.0), (104, 20.0, 1.0), (105, 21.0, 1.0), (107, 22.0, 1.5),
    (100, 19.0, 2.0), (101, 20.0, 2.0), (102, 21.0, 2.0),
    (97, 19.0, 3.0), (98, 20.0, 3.0), (99, 21.0, 3.0),
    (96, 19.5, 4.0), (110, 21.0, 4.0),
    (27, 0.0, -0.5),  # Escape (above the number row)
]
_X_MAX, _Y_MIN, _Y_MAX = 22.0, -0.5, 4.0

# Firefox / legacy aliases -> canonical JS keyCode
_JS_ALIASES = {173: 189, 61: 187, 59: 186, 224: 91, 225: 18}

# ASCII character -> JS keyCode of the key that produces it (US layout)
_ASCII_TO_JS: dict[int, int] = {
    8: 8, 9: 9, 10: 13, 13: 13, 27: 27, 32: 32, 127: 46,
    16: 16, 17: 17, 18: 18,
    44: 188, 46: 190, 47: 191, 59: 186, 61: 187, 45: 189, 39: 222,
    91: 219, 92: 220, 93: 221, 96: 192,
    33: 49, 64: 50, 35: 51, 36: 52, 37: 53, 94: 54, 38: 55, 42: 56, 40: 57, 41: 48,
    95: 189, 43: 187, 58: 186, 34: 222, 60: 188, 62: 190, 63: 191,
    123: 219, 125: 221, 124: 220, 126: 192,
}
for _c in range(48, 58):
    _ASCII_TO_JS[_c] = _c
for _c in range(65, 91):
    _ASCII_TO_JS[_c] = _c
    _ASCII_TO_JS[_c + 32] = _c  # lower-case letter -> same key


def _build_luts() -> tuple[np.ndarray, np.ndarray]:
    js = np.arange(256, dtype=np.int64)
    for src, dst in _JS_ALIASES.items():
        js[src] = dst
    js[0] = UNK_ID
    asc = np.full(256, UNK_ID, dtype=np.int64)
    for src, dst in _ASCII_TO_JS.items():
        asc[src] = dst
    return js, asc


_JS_LUT, _ASCII_LUT = _build_luts()


def detect_scheme(codes: np.ndarray) -> str:
    """Guess whether codes are JS keyCodes or ASCII characters.

    In ordinary text lower-case letters dominate. Under JS keyCodes letters are
    65-90 and 97-105 are numpad digits (rare); under ASCII 97-122 dominates.
    """
    codes = np.asarray(codes).ravel()
    upper = np.count_nonzero((codes >= 65) & (codes <= 90))
    lower = np.count_nonzero((codes >= 97) & (codes <= 122))
    return "ascii" if lower > upper else "js"


def normalize_keycodes(codes: np.ndarray, scheme: str = "js") -> np.ndarray:
    """Map raw codes to the shared id space (1..255). Returns int64."""
    codes = np.asarray(codes, dtype=np.int64)
    lut = {"js": _JS_LUT, "ascii": _ASCII_LUT}[scheme]
    inside = (codes > 0) & (codes < 256)
    out = np.full(codes.shape, UNK_ID, dtype=np.int64)
    out[inside] = lut[codes[inside]]
    return out


def layout_table() -> np.ndarray:
    """[VOCAB_SIZE, 4] float32: (x, y, hand, known) for every key id.

    x, y are scaled to [0, 1]; hand is -1 left / +1 right / 0 thumb-or-modifier;
    known is 1 for keys with a physical position. PAD/UNK/MASK rows are zero.
    """
    tab = np.zeros((VOCAB_SIZE, 4), dtype=np.float32)

    def put(code: int, x: float, y: float, hand: float) -> None:
        tab[code] = ((x / _X_MAX), (y - _Y_MIN) / (_Y_MAX - _Y_MIN), hand, 1.0)

    for row, keys in enumerate(_ROWS):
        for code, x in keys:
            hand = 0.0 if code in _THUMB_OR_MOD else (-1.0 if x < _HAND_SPLIT[row] else 1.0)
            put(code, x, float(row), hand)
    for code, x, y in _EXTRA:
        put(code, x, y, 0.0 if code == 27 else 1.0)
    return tab
