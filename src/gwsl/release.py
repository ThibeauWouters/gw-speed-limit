"""A catalogue as a dataset on Hugging Face: its runs, cards and tables, in the layout of ``gwsl.cards``.

    gwsl catalogue publish cat --repo-id speed-limits/catalogue
    gwsl catalogue remake --repo-id speed-limits/catalogue

The folder of a catalogue (``gwsl.workflow``) holds folders of runs, each with ``catalogue.json``, ``exact.json``
(``gwsl reweight``) and ``comparison.json`` (``gwsl catalogue compare``): ``seed<N>`` for the default settings,
``escalated/seed<N>`` (or several batches under ``escalated/``) and any other rerun in ``<variant>/seed<N>`` (e.g.
``high-precision/seed1``). Each run that is done and reweighted goes in the dataset at

    <event>/<waveform>/<rung>/<hardware>/seed<N>[-<variant>]/{result.json,samples.npz,exact.npz,card.npz}

under the hardware it ran on (``hardware.label`` of its ``result.json``), with ``-<variant>`` from the first folder
under the root of the catalogue (none for ``seed<N>``).

The cards show the runs of every kind of hardware, each with its own line style (``cards: "all"`` in the release's
settings): a publish remakes the card of every setup it adds a run to. With ``cards: "reference"`` they show the runs
on the reference hardware (``rtx-4500-ada``) only, and a card is remade only when the publish holds a run of it on that
hardware, so a publish of runs on other hardware leaves every card as it was. ``remake`` makes every card and README
again from the dataset as it is, e.g. after a change of the cards or of that setting. Every run, on any hardware, is a row of ``runs.csv``, with what the comparison with the LVK says of it:
its largest JSD against the LVK (``jsd_lvk_max_mbit``, ``jsd_lvk_param``) and its ``flags`` (``gwsl.workflow``):

- ``jsd>50mbit``, ``ess<0.9``, ``detector_left_out``, ``mc_rail``: as ``gwsl.workflow.run_flags``;
- ``<variant>_differs`` (e.g. ``high_precision_differs``): a seed and its rerun of a checked variant (``CHECKS``)
  differ by more than the escalation's thresholds (``gwsl.workflow.PAIR_JSD``, ``PAIR_DLNZ``);
- ``chosen``: the run that the catalogue's rule picks for the event (``gwsl.workflow.chosen``).

The rows of runs already in the dataset are kept as they are. ``hardware.csv`` compares each run on other hardware with
the run of the same name (seed and variant) on the reference hardware, or with the chosen run where there is none:
ln Z under the exact likelihood, the total time, and the largest JSD between the two posteriors over the headline
parameters (``gwsl.workflow.seed_pair``). The dataset's README sums it up per hardware.

The text of the dataset's README (``title``, ``about``, ``notes``), the likely causes of flags (``causes``) and the
reference hardware are those of our catalogue (``catalogue_release/`` in the package) unless given.
"""
import csv
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from . import cards
from .cards import _count, _rel, _total, evidence, find_runs, setup_of, variant
from .posterior import CARD_DATA, has_posterior
from .posterior import write as write_card_data

TEXT = Path(__file__).parent / "catalogue_release"
DATA = ("result.json", "samples.npz", "exact.npz", "card.npz")
MEANING = {"ess<0.9": "the ESS fraction of the reweighting to the exact likelihood is below 0.9",
           "detector_left_out": "a detector of the LVK analysis has no usable data here",
           "mc_rail": "over 1% of the posterior lies in the outer 1% of the chirp-mass prior (the LVK's range)"}
HARDWARE_COLUMNS = ["event", "waveform", "rung", "hardware", "seed", "variant", "reference_hardware", "reference_run",
                    "log_evidence_exact", "reference_log_evidence_exact", "delta_log_evidence", "time_total",
                    "reference_time_total", "speed_up", "jsd_max_mbit", "jsd_param", "path"]


def release(title=None, about=None, notes=None, causes=None, reference_hardware=None, cards=None):
    """The text and settings of a release: those of our catalogue (``catalogue_release/``) unless given. ``cards``:
    the runs on the cards, ``all`` (every kind of hardware) or ``reference`` (the reference hardware only)."""
    settings = json.loads((TEXT / "release.json").read_text())
    cards = cards or settings.get("cards", "reference")
    if cards not in ("all", "reference"):
        raise ValueError(f"cards is 'all' or 'reference', not {cards!r}")
    return {"title": title or settings["title"],
            "about": (about if about is not None else (TEXT / "about.md").read_text()).strip(),
            "notes": notes if notes is not None else (TEXT / "notes.md").read_text(),
            "causes": causes if causes is not None else settings["causes"],
            "reference_hardware": reference_hardware or settings["reference_hardware"],
            "all_hardware": cards == "all", "checks": settings["checks"]}


def local_runs(folder, root=".", log=print):
    """The runs of the folder of a catalogue that are done and reweighted to the exact likelihood, each a dictionary
    with its folder (``dir``), its ``result.json`` (``info``), its path in the dataset (``path``) and what the
    comparison with the LVK says of it (``annotation``, None if it was not compared). The paths in ``catalogue.json``
    are relative to ``root``, the folder the catalogue was run from."""
    folder, root = Path(folder), Path(root)
    out = {}
    for record in sorted(folder.rglob("catalogue.json")):
        parts = record.parent.relative_to(folder).parts
        name = parts[0] if parts and not re.fullmatch(r"seed\d+", parts[0]) else ""
        compared = record.parent / "comparison.json"
        comparison = json.loads(compared.read_text()) if compared.exists() else {}
        for event, entry in sorted(json.loads(record.read_text())["events"].items()):
            if entry.get("status") != "done":
                continue
            run = root / entry["path"]
            if not (run / "exact.npz").exists():
                log(f"{run}: not reweighted to the exact likelihood, left out")
                continue
            info = json.loads((run / "result.json").read_text())
            path = "/".join([info["event"], info["waveform"], info["rung"], info["hardware"]["label"],
                             f"seed{info['settings']['seed']}" + (f"-{name}" if name else "")])
            if path in out:
                raise ValueError(f"two runs of {path}: {out[path]['dir']} and {run}")
            c = comparison.get(event, {})
            annotation = None
            if "jsd_after_max" in c:
                from .workflow import run_flags

                annotation = {"jsd_lvk_max_mbit": round(1e3 * c["jsd_after_max"], 1),
                              "jsd_lvk_param": c["jsd_after_worst"], "flags": run_flags(c)}
            else:
                log(f"{run}: not compared with the LVK, so without a JSD or flags in runs.csv")
            out[path] = {"dir": run, "info": info, "path": path, "annotation": annotation}
    return list(out.values())


def _link(source, target):
    """A symbolic link at ``target`` to the file ``source``, replacing what is there."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(Path(source).resolve())


def _read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _chosen(runs):
    """The run of a setup that the catalogue's rule picks, from runs on the reference hardware (``gwsl.workflow``):
    its folder name, or None without a ``seed1``."""
    from .workflow import chosen

    by_name = {Path(r["dir"]).name: r for r in runs}
    if "seed1" not in by_name:
        return None
    escalated = by_name.get("seed1-escalated")
    return chosen(evidence(by_name["seed1"])[2], escalated and evidence(escalated)[2])


def _check(a, b):
    """The largest JSD [bits] between two runs under the exact likelihood, its parameter, and ln Z(b) - ln Z(a)."""
    from .workflow import seed_pair

    j, param = seed_pair(a["dir"], b["dir"])
    return j, param, evidence(b)[0] - evidence(a)[0]


def annotate(stage, local, previous, remade, text):
    """What the comparison with the LVK says of every run in ``stage`` (the columns of ``runs.csv``) and the warnings
    on the cards of the ``remade`` setups, as ``gwsl.cards.build`` takes them. Runs in this publish (``local``) take
    theirs from their comparison and the others keep their row of the dataset's ``runs.csv`` (``previous``); in the
    remade setups the ``chosen`` and ``<variant>_differs`` flags are worked out again from the runs."""
    from .workflow import PAIR_DLNZ, PAIR_JSD

    kept = {}
    for row in previous:
        extra = {k: v for k, v in row.items() if k not in cards.RUN_COLUMNS}
        if "flags" in extra:
            extra["flags"] = extra["flags"].split()
        kept[row["path"]] = extra
    mine = {r["path"]: r["annotation"] for r in local}
    runs = find_runs(stage)
    out = {}
    for r in runs:
        path = _rel(r["dir"], stage)
        a = mine[path] if path in mine else kept.get(path)
        if a is not None:
            out[path] = {k: (list(v) if isinstance(v, list) else v) for k, v in a.items()}
    setups = {}
    reference = text["reference_hardware"]
    for key in sorted(remade):
        mine_ = [r for r in runs if setup_of(r) == key and r["info"]["hardware"]["label"] == reference]
        by_name = {Path(r["dir"]).name: r for r in mine_}
        for r in mine_:
            a = out.get(_rel(r["dir"], stage))
            if a is not None and "flags" in a:
                a["flags"] = [f for f in a["flags"] if f != "chosen" and not f.endswith("_differs")]
        checks = {}
        for name, plain in by_name.items():
            for v in text["checks"]:
                if variant(plain) == "" and f"{name}-{v}" in by_name:
                    j, param, dlnz = _check(plain, by_name[f"{name}-{v}"])
                    checks[(name, v)] = (j, param, dlnz)
                    if j > PAIR_JSD or abs(dlnz) > PAIR_DLNZ:
                        for n in (name, f"{name}-{v}"):
                            out.setdefault(_rel(by_name[n]["dir"], stage), {}).setdefault("flags", []).append(
                                f"{v.replace('-', '_')}_differs")
        chosen = _chosen(mine_)
        if chosen is None:
            continue
        a = out.setdefault(_rel(by_name[chosen]["dir"], stage), {})
        a.setdefault("flags", []).append("chosen")
        lines = []
        bad = [f for f in a["flags"] if f != "chosen" and not f.endswith("_differs")]
        if bad:
            event = key[0]
            lines.append(f"Flagged: the chosen run ({chosen}, by the catalogue's rule) has {', '.join(bad)}, with a "
                         f"largest JSD against the LVK of {float(a['jsd_lvk_max_mbit']):.1f} millibits in "
                         f"{a['jsd_lvk_param']}" + "".join(f"; {f}: {MEANING[f]}" for f in bad if f in MEANING)
                         + (f". Likely cause: {text['causes'][event]}." if event in text["causes"] else "."))
        for (name, v), (j, param, dlnz) in checks.items():
            if name == chosen.partition("-")[0] and (j > PAIR_JSD or abs(dlnz) > PAIR_DLNZ):
                what = f" ({text['checks'][v]})" if text["checks"][v] else ""
                lines.append(f"Flagged: the default {name} and {name}-{v}{what} disagree, with a largest JSD between "
                             f"them of {1e3 * j:.1f} millibits in {param} and Delta ln Z = {dlnz:+.2f}.")
        if lines:
            setups["/".join(key)] = lines
    # the columns in the order of the comparison, the flags last
    order = ["jsd_lvk_max_mbit", "jsd_lvk_param", "flags"]
    for path, a in out.items():
        out[path] = {k: a[k] for k in [*order, *sorted(set(a) - set(order))] if k in a}
    return {"runs": out, "setups": setups}


def _pairs(runs, reference):
    """Each run on other hardware and the run on the reference hardware it is compared with: the run of the same name
    (seed and variant) in the same setup, or the chosen run where there is none (None without either)."""
    out = []
    for key in sorted({setup_of(r) for r in runs}):
        mine = [r for r in runs if setup_of(r) == key]
        ref = {Path(r["dir"]).name: r for r in mine if r["info"]["hardware"]["label"] == reference}
        chosen = _chosen(list(ref.values()))
        for r in mine:
            if r["info"]["hardware"]["label"] != reference:
                out.append((r, ref.get(Path(r["dir"]).name) or ref.get(chosen)))
    return out


def hardware_rows(stage, pairs, todo, previous, reference):
    """The rows of ``hardware.csv``: for each pair of ``_pairs``, ln Z under the exact likelihood, the total time and
    the largest JSD between the two posteriors [millibits]. The pairs with a run in ``todo`` (paths) are worked out
    again; the others keep their row of the dataset's ``hardware.csv`` (``previous``)."""
    kept = {row["path"]: row for row in previous}
    rows = []
    for run, ref in pairs:
        path = _rel(run["dir"], stage)
        if path in kept and path not in todo and (ref is None or _rel(ref["dir"], stage) not in todo):
            rows.append(kept[path])
            continue
        i = run["info"]
        z = evidence(run)[0]
        row = {"event": i["event"], "waveform": i["waveform"], "rung": i["rung"], "hardware": i["hardware"]["label"],
               "seed": i["settings"]["seed"], "variant": variant(run), "reference_hardware": reference,
               "reference_run": "", "log_evidence_exact": f"{z:.4f}", "reference_log_evidence_exact": "",
               "delta_log_evidence": "", "time_total": f"{_total(i):.2f}", "reference_time_total": "", "speed_up": "",
               "jsd_max_mbit": "", "jsd_param": "", "path": path}
        if ref is not None:
            j, param, _ = _check(ref, run)
            z_ref, t_ref = evidence(ref)[0], _total(ref["info"])
            row.update(reference_run=Path(ref["dir"]).name, reference_log_evidence_exact=f"{z_ref:.4f}",
                       delta_log_evidence=f"{z - z_ref:.4f}", reference_time_total=f"{t_ref:.2f}",
                       speed_up=f"{t_ref / _total(i):.3f}", jsd_max_mbit=f"{1e3 * j:.1f}", jsd_param=param)
        rows.append(row)
    return rows


def hardware_section(rows, reference, all_hardware=False):
    """The section of the dataset's README on the runs on other hardware, from the rows of ``hardware.csv`` ("" if
    there are none). ``all_hardware``: whether the cards and tables show the runs of every kind of hardware."""
    if not rows:
        return ""
    shown = ("The cards and the tables above show the runs of every kind of hardware, each kind with its own line style "
             f"on the cards; the reference hardware is `{reference}`." if all_hardware else
             f"The cards and the tables above show the runs on the reference hardware (`{reference}`) only.")
    lines = ["## Other hardware", "",
             (f"{shown} The runs on "
             "other hardware are in the same folders, under their own hardware label, and in `runs.csv`. "
             "`hardware.csv` compares each of them with the run of the same seed and settings on the reference "
             "hardware (or with the chosen run where there is none): ln Z under the exact likelihood "
             "(`delta_log_evidence` is theirs minus the reference's), the total time (`speed_up` is the reference's "
             "over theirs), and the largest JSD between the two posteriors over M_c, q, chi_eff, chi_p, d_L, theta_jn, "
             "ra and dec (`jsd_max_mbit`, in millibits)."), "",
             ("| hardware | runs | events | median Delta ln Z | median abs(Delta ln Z) | median max JSD [mbit] | "
              "90% max JSD [mbit] | median total time | median speed-up |"), "|---|---|---|---|---|---|---|---|---|"]
    number = lambda v: float(v) if v not in ("", None) else np.nan
    for label in sorted({r["hardware"] for r in rows}):
        mine = [r for r in rows if r["hardware"] == label]
        dz = np.array([number(r["delta_log_evidence"]) for r in mine])
        jsd = np.array([number(r["jsd_max_mbit"]) for r in mine])
        speed = np.array([number(r["speed_up"]) for r in mine])
        t = np.array([number(r["time_total"]) for r in mine])
        q = lambda x, p, f: format(np.nanquantile(x, p), f) if np.isfinite(x).any() else "-"
        lines.append(f"| `{label}` | {len(mine)} | {len({r['event'] for r in mine})} | {q(dz, 0.5, '+.3f')} | "
                     f"{q(np.abs(dz), 0.5, '.3f')} | {q(jsd, 0.5, '.1f')} | {q(jsd, 0.9, '.1f')} | "
                     f"{q(t, 0.5, '.1f')} s | {q(speed, 0.5, '.2f')} |")
    return "\n".join(lines) + "\n"


def _setup_readme(folder, reference_runs, others, reference):
    """The README of a setup (``gwsl.cards.setup_readme``, of the runs on the reference hardware), and a line on its
    runs on other hardware."""
    cards.setup_readme(folder, reference_runs)
    by_label = {}
    for r in others:
        by_label.setdefault(r["info"]["hardware"]["label"], []).append(Path(r["dir"]).name)
    listed = "; ".join(f"`{label}` ({', '.join(names)})" for label, names in sorted(by_label.items()))
    with open(folder / "README.md", "a") as f:
        f.write(f"\nThe card shows the runs on `{reference}` only. This setup also has runs on other hardware, in the "
                f"same folder: {listed}. [hardware.csv](../../../hardware.csv) compares each of them with the same "
                "run on the reference hardware.\n")


def _download(repo_id, revision, patterns):
    """The files of ``patterns`` from the dataset at ``revision``, in the cache of huggingface_hub (so a later publish
    only downloads what changed): the folder of the snapshot."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, repo_type="dataset", revision=revision, allow_patterns=patterns))


def publish(folder, repo_id=None, root=".", out=None, jobs=1, message=None, reference="lvk", private=True,
            download=True, log=print, **text):
    """Add the runs of the folder of a catalogue to a dataset on Hugging Face, remaking the cards of the setups with
    a new run (on any hardware, or with ``cards: "reference"`` on the reference hardware), the READMEs, ``runs.csv``
    and ``hardware.csv``.

    Only what the cards and tables need is downloaded: every ``result.json`` and ``exact.npz`` of the dataset, its
    ``runs.csv`` and ``hardware.csv``, and the posteriors of the runs on the cards to be remade and of the runs to be
    compared across hardware (``card.npz``, see ``gwsl.posterior``, or ``samples.npz`` where a run has none). Each new
    run gets its ``card.npz``, which is committed with it. Everything is committed together on top of the revision that was downloaded, so if
    someone else publishes in the meantime the commit fails, and running it again includes their runs.

    Args:
        folder: the folder of the catalogue (see the module).
        repo_id: the dataset, e.g. ``speed-limits/catalogue`` (created private if it does not exist).
        root: the folder the catalogue was run from (the paths in ``catalogue.json`` are relative to it).
        out: a folder to build the dataset's new files in, without committing them (by default a temporary folder,
            and a commit).
        jobs: processes for the cards.
        reference: the grey reference of the cards, ``lvk`` (the LVK posterior) or ``rung`` (``gwsl.cards``).
        download: False to build from the local runs alone, without reading the dataset (with ``out``).
        text: ``title``, ``about``, ``notes``, ``causes``, ``reference_hardware``, ``cards`` (see ``release``).

    Returns:
        The commit, or with ``out`` the list of the files that would be committed.
    """
    if not out and not (repo_id and download):
        raise ValueError("without a dataset to commit to (repo_id, download), give a folder to build in (out)")
    log = log or (lambda m: None)
    text = release(**text)
    hw = text["reference_hardware"]
    local = local_runs(folder, root, log)
    if not local:
        raise FileNotFoundError(f"there are no reweighted runs in {folder}")
    all_hw = text["all_hardware"]
    remade = {setup_of(r) for r in local if all_hw or r["info"]["hardware"]["label"] == hw}
    head = None
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(out) if out else Path(tmp)
        stage.mkdir(parents=True, exist_ok=True)
        previous, previous_hw = [], []
        if repo_id and download:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
            head = api.repo_info(repo_id, repo_type="dataset").sha
            snapshot = _download(repo_id, head, ["*/*/*/*/seed*/result.json", "*/*/*/*/seed*/exact.npz", "runs.csv",
                                                 "hardware.csv"])
            previous, previous_hw = _read_csv(snapshot / "runs.csv"), _read_csv(snapshot / "hardware.csv")
            for p in snapshot.glob("*/*/*/*/seed*/*"):
                if p.name in DATA:
                    _link(p, stage / p.relative_to(snapshot))
        for r in local:
            target = stage / r["path"]
            if target.exists():
                for p in target.iterdir():
                    p.unlink()
            for name in DATA:
                if (Path(r["dir"]) / name).exists():
                    _link(Path(r["dir"]) / name, target / name)
            if not (target / CARD_DATA).exists():
                write_card_data(target)
        mine = {r["path"] for r in local}
        runs = find_runs(stage)
        pairs = _pairs(runs, hw)
        todo = [(a, b) for a, b in pairs
                if _rel(a["dir"], stage) in mine or (b is not None and _rel(b["dir"], stage) in mine)
                or _rel(a["dir"], stage) not in {row["path"] for row in previous_hw}]
        need = {_rel(r["dir"], stage) for r in runs
                if setup_of(r) in remade and (all_hw or r["info"]["hardware"]["label"] == hw)}
        need |= {_rel(r["dir"], stage) for pair in todo for r in pair if r is not None}
        missing = sorted(p for p in need if not has_posterior(stage / p))
        if missing:
            if head is None:
                raise FileNotFoundError(f"the posterior (card.npz or samples.npz) is missing from "
                                        f"{_count(len(missing), 'run')}, e.g. {missing[0]}")
            # card.npz where the dataset has it (a few hundred kB), else samples.npz (about 20 MB)
            for name in (CARD_DATA, "samples.npz"):
                todo_ = [p for p in missing if not has_posterior(stage / p)]
                if not todo_:
                    break
                log(f"downloading {name} of {_count(len(todo_), 'run')}")
                snapshot = _download(repo_id, head, [f"{p}/{name}" for p in todo_])
                for p in todo_:
                    if (snapshot / p / name).exists():
                        _link(snapshot / p / name, stage / p / name)
        annotations = annotate(stage, local, previous, remade, text)
        rows = hardware_rows(stage, pairs, mine, previous_hw, hw)
        notes = hardware_section(rows, hw, all_hw) + ("\n" + text["notes"] if rows and text["notes"] else text["notes"])
        setups = cards.build(stage, repo_id, only=remade, log=log, reference=reference, jobs=jobs,
                             annotations=annotations, hardware=None if all_hw else hw, title=text["title"],
                             about=text["about"], notes=notes, window_note=False)
        cards.write_runs(stage, find_runs(stage), annotations)
        files = [Path(r["path"]) / name for r in local for name in DATA if (stage / r["path"] / name).exists()]
        files += [Path(*k) / name for k in sorted(remade) for name in ("card.pdf", "card.png", "README.md")]
        others = {}
        for run, _ in pairs:
            others.setdefault(setup_of(run), []).append(run)
        touched = remade | {setup_of(r) for r in local}
        for key in sorted(k for k in others if k in touched and not all_hw):   # with all_hw, the card shows them
            folder_ = stage.joinpath(*key)
            ref_runs = next((s["runs"] for s in setups if (s["event"], s["waveform"], s["rung"]) == key), [])
            if ref_runs:
                _setup_readme(folder_, ref_runs, others[key], hw)
                files.append(Path(*key) / "README.md")
        files += [Path(e) / "README.md" for e in sorted({k[0] for k in remade})]
        files += [Path("README.md"), Path("runs.csv")]
        if rows:
            with open(stage / "hardware.csv", "w", newline="") as f:
                w = csv.DictWriter(f, HARDWARE_COLUMNS)
                w.writeheader()
                w.writerows({k: row.get(k, "") for k in HARDWARE_COLUMNS} for row in rows)
            files.append(Path("hardware.csv"))
        files = list(dict.fromkeys(files))
        if out:
            log(f"{_count(len(files), 'file')} to commit, in {stage}")
            return files
        from huggingface_hub import CommitOperationAdd

        labels = sorted({r["info"]["hardware"]["label"] for r in local})
        default = (f"Add {_count(len(local), 'run')} ({', '.join(labels)}) of "
                   f"{_count(len({r['info']['event'] for r in local}), 'event')}")
        operations = [CommitOperationAdd(f.as_posix(), str((stage / f).resolve())) for f in files]
        return api.create_commit(repo_id, operations, commit_message=message or default, repo_type="dataset",
                                 parent_commit=head)


def remake(repo_id, out=None, jobs=1, reference="lvk", message=None, events=None, log=print, **text):
    """Make every card and README of a dataset again from the dataset as it is, without adding runs: after a change of
    the cards, or of which runs they show (``cards`` in the release's settings).

    Only what the cards need is downloaded, at one revision: every ``result.json``, ``exact.npz`` and ``card.npz``
    (``samples.npz`` where a run has no ``card.npz``), ``runs.csv`` and ``hardware.csv``. The rows of ``runs.csv`` are
    kept, and the ``chosen`` and ``<variant>_differs`` flags, with the warnings on the cards that come with them, are
    worked out again as a publish does (``annotate``); the remake stops if ``runs.csv`` would then differ from the
    dataset's, so that it changes the cards and READMEs and nothing else. ``hardware.csv`` is left as it is. The cards,
    the READMEs of the setups and events and the dataset's README are committed together on top of the revision that
    was downloaded, so a publish in the meantime makes the commit fail.

    Args:
        repo_id: the dataset, e.g. ``speed-limits/catalogue``.
        out: a folder to build the files in, without committing them (by default a temporary folder, and a commit).
        jobs: processes for the cards.
        reference: the grey reference of the cards, ``lvk`` or ``rung`` (``gwsl.cards``).
        message: the commit message.
        events: only the setups of these events, to check a remake (with ``out``; the dataset's README then lists only
            them).
        text: ``title``, ``about``, ``notes``, ``causes``, ``reference_hardware``, ``cards`` (see ``release``).

    Returns:
        The commit, or with ``out`` the list of the files that would be committed.
    """
    from huggingface_hub import HfApi

    if events and not out:
        raise ValueError("a remake of some events only is a check: give a folder to build in (out)")
    log = log or (lambda m: None)
    text = release(**text)
    hw, all_hw = text["reference_hardware"], text["all_hardware"]
    api = HfApi()
    head = api.repo_info(repo_id, repo_type="dataset").sha
    prefixes = [f"{e}/" for e in events] if events else [""]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(out) if out else Path(tmp)
        stage.mkdir(parents=True, exist_ok=True)
        log(f"downloading the runs of {repo_id} at {head[:10]}")
        data = _download(repo_id, head, [f"{p}*/*/*/seed*/{name}" for p in prefixes
                                         for name in ("result.json", "exact.npz", CARD_DATA)] + ["runs.csv", "hardware.csv"])
        previous, previous_hw = _read_csv(data / "runs.csv"), _read_csv(data / "hardware.csv")
        if events:
            previous = [r for r in previous if r["event"] in events]
            previous_hw = [r for r in previous_hw if r["event"] in events]
        for p in data.glob("*/*/*/*/seed*/*"):
            if p.name in DATA:
                _link(p, stage / p.relative_to(data))
        runs = find_runs(stage)
        missing = sorted(_rel(r["dir"], stage) for r in runs if not has_posterior(r["dir"]))
        if missing:
            log(f"downloading the samples.npz of {_count(len(missing), 'run')} without {CARD_DATA}")
            samples = _download(repo_id, head, [f"{p}/samples.npz" for p in missing])
            for p in missing:
                _link(samples / p / "samples.npz", stage / p / "samples.npz")
        remade = {setup_of(r) for r in runs}
        log(f"{_count(len(runs), 'run')} in {_count(len(remade), 'setup')}")
        annotations = annotate(stage, [], previous, remade, text)
        cards.write_runs(stage, runs, annotations)
        ours = _read_csv(stage / "runs.csv")
        same = ours == previous
        if same and not events:
            same = (stage / "runs.csv").read_bytes() == (data / "runs.csv").read_bytes()
        if not same:
            mine = {r["path"]: r for r in ours}
            changed = [r["path"] for r in previous if mine.get(r["path"]) != r] or ["(the order or the columns)"]
            raise ValueError(f"the remade runs.csv differs from the dataset's in {_count(len(changed), 'run')}, e.g. "
                             f"{changed[:3]}: the remake would change more than the cards")
        notes = hardware_section(previous_hw, hw, all_hw)
        notes += "\n" + text["notes"] if previous_hw and text["notes"] else text["notes"]
        setups = cards.build(stage, repo_id, log=log, reference=reference, jobs=jobs, annotations=annotations,
                             hardware=None if all_hw else hw, title=text["title"], about=text["about"], notes=notes,
                             window_note=False)
        cards.write_runs(stage, runs, annotations)          # the dataset's: dataset_card writes only those on the cards
        if not all_hw:
            others = {}
            for r in runs:
                if r["info"]["hardware"]["label"] != hw:
                    others.setdefault(setup_of(r), []).append(r)
            for s in setups:
                key = (s["event"], s["waveform"], s["rung"])
                if key in others:
                    _setup_readme(s["folder"], s["runs"], others[key], hw)
        keys = sorted({(s["event"], s["waveform"], s["rung"]) for s in setups})
        files = [Path(*k) / name for k in keys for name in ("card.pdf", "card.png", "README.md")]
        files += [Path(e) / "README.md" for e in sorted({k[0] for k in keys})] + [Path("README.md")]
        if out:
            log(f"{_count(len(files), 'file')} to commit, in {stage}")
            return files
        from huggingface_hub import CommitOperationAdd

        default = "Remake the cards with the runs of every hardware" if all_hw else "Remake the cards"
        operations = [CommitOperationAdd(f.as_posix(), str((stage / f).resolve())) for f in files]
        return api.create_commit(repo_id, operations, commit_message=message or default, repo_type="dataset",
                                 parent_commit=head)

