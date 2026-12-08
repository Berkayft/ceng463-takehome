"""Small helpers for saving tables/figures and recording the environment."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib.metadata import version

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})


class Raw(str):
    """A table cell that is already valid LaTeX and must not be escaped."""


def _latex_escape(s: str) -> str:
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}"), ("<", r"$<$"), (">", r"$>$")]:
        s = s.replace(a, b)
    return s


def save_table(df: pd.DataFrame, name: str, caption: str, label: str | None = None,
               float_fmt: str | dict = "{:.3f}", index: bool = False, col_format: str | None = None,
               size: str = r"\small"):
    """Write <name>.csv (full precision) and <name>.tex (booktabs table).

    float_fmt is either one format for every float column or a dict
    {column: format}; columns missing from the dict use '{:.3f}'."""
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=index)
    out = df.reset_index() if index else df.copy()
    cols = [_latex_escape(str(c)) for c in out.columns]
    fmts = [float_fmt.get(c, "{:.3f}") if isinstance(float_fmt, dict) else float_fmt for c in out.columns]

    def fmt(v, f):
        if isinstance(v, float):
            return "--" if pd.isna(v) else f.format(v)
        if isinstance(v, Raw):
            return str(v)
        return _latex_escape(str(v))

    col_format = col_format or "l" * len(cols)
    lines = [r"\begin{table}[htbp]", r"\centering", size,
             rf"\caption{{{caption}}}", rf"\label{{{label or 'tab:' + name}}}",
             rf"\begin{{tabular}}{{{col_format}}}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    for row in out.itertuples(index=False):
        lines.append(" & ".join(fmt(v, f) for v, f in zip(row, fmts)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (C.TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def save_fig(fig, name: str):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.pdf")
    fig.savefig(C.FIGURES / f"{name}.png", dpi=150)
    plt.close(fig)


def save_json(obj, name: str):
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


def environment_summary() -> dict:
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "logical_cpus": sysctl("hw.ncpu"),
        "ram_gb": round(int(sysctl("hw.memsize") or 0) / 2**30, 1),
    }
    for pkg in ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib"]:
        info[pkg] = version(pkg)
    return info


def write_environment():
    info = environment_summary()
    save_json(info, "environment")
    lines = [f"{k}: {v}" for k, v in info.items()]
    (C.RESULTS / "environment.txt").write_text("\n".join(lines) + "\n")
    return info


def cached(name: str, key: str, compute):
    """Return compute() from results/cache/<name>.pkl when the stored key
    matches; otherwise compute, store and return it. Keys should describe
    everything the result depends on (search space, data size, ...)."""
    import pickle
    path = C.RESULTS / "cache" / f"{name}.pkl"
    if path.exists():
        obj = pickle.loads(path.read_bytes())
        if obj.get("key") == key:
            print(f"    [cache] {name}", flush=True)
            return obj["value"]
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"key": key, "value": value}))
    return value
