"""The plotting style of every figure: the ``ja-v1.5`` matplotlib style (serif text, inward ticks on all four sides, no
grid, legends without frames) and one colour per role, read from ``style/colours.txt``.

Text is set with LaTeX if a ``latex`` binary is on the path, and with matplotlib's Computer Modern otherwise (set
``GWSL_USETEX`` to 0 or 1 to force either). The two render slightly differently.
"""
import functools
import os
import re
import shutil
from pathlib import Path

STYLE = Path(__file__).parent / "style"


def _colours():
    out = {}
    for line in (STYLE / "colours.txt").read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z_]\w*)\s*:\s*(#[0-9a-fA-F]{6})\b", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


C = _colours()


def use_style(tex=None):
    """Set the house style, and return ``matplotlib.pyplot``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(STYLE / "ja-v1.5.mplstyle")
    if tex is None:
        flag = os.environ.get("GWSL_USETEX")
        tex = shutil.which("latex") is not None if flag is None else flag == "1"
    plt.rcParams["text.usetex"] = tex
    if tex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb}"
        _cache_font_encodings()
    else:
        plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                             "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
    plt.rcParams["figure.facecolor"] = "w"
    return plt


def _cache_font_encodings():
    """Keep the font encodings that matplotlib reads for LaTeX text. Each piece of text has its own fonts, and each
    font reads and parses its encoding file (``dviread._parse_enc``) again, which takes most of the time of saving a
    figure with a lot of text (about 2 s of each of the two saves of a card). The encoding depends only on the file, so
    it is kept once read; with a matplotlib that has no ``_parse_enc``, nothing changes."""
    from matplotlib import dviread

    parse = getattr(dviread, "_parse_enc", None)
    if parse is not None and not hasattr(parse, "cache_info"):
        dviread._parse_enc = functools.lru_cache(maxsize=None)(parse)
