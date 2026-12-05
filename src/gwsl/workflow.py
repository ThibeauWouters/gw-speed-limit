"""The workflow of a catalogue: two seeds of every event, an escalation of those whose seeds disagree, the run chosen
for each event, and the flags of the runs.

    gwsl catalogue run --preset default --seed 1 --out cat/seed1        every event at the default settings, seed 1
    gwsl catalogue run --preset default --seed 2 --out cat/seed2        and seed 2
    gwsl reweight cat/seed1; gwsl reweight cat/seed2                    each run reweighted to the exact likelihood
    gwsl catalogue compare cat/seed1; gwsl catalogue compare cat/seed2  each run against the LVK (gwsl.compare)
    gwsl catalogue escalate cat                                         the events to run again -> cat/escalate.txt
    gwsl catalogue run --preset escalated --seed 1 --events ... --out cat/escalated/seed1   (and seed 2; reweight, compare)
    gwsl catalogue summarise cat                                        the tables, the chosen runs and the flags

The rules:

- The seed pair: 5000 draws of each seed's posterior under the exact likelihood (``gwsl.compare.exact_draws``), the
  largest JSD between them over the headline parameters (``pair``), and |ln Z_exact(1) - ln Z_exact(2)|
  (``dlnz_seeds``).
- Escalation: an event whose seed pair has ``pair`` > 0.03 bits or ``dlnz_seeds`` > 0.5 runs again at the escalated
  preset (``gwsl.catalogue.PRESETS``), both seeds.
- The chosen run of an event: seed 1 at the default settings, or seed 1 escalated if the event was escalated, unless
  the escalated run's ESS fraction of the exact reweighting is below 0.9 while the default's is not.
- The flags of a run: ``jsd>50mbit`` (its largest JSD against the LVK after the exact reweighting is above 0.05 bits),
  ``ess<0.9`` (the ESS fraction of the exact reweighting), and ``detector_left_out`` and ``mc_rail`` where the
  comparison has them.

The folders of a catalogue are, under its root, ``seed1``, ``seed2`` and ``escalated/seed1``, ``escalated/seed2``;
``summarise`` also takes other folders (several escalation batches, for instance).
"""
import json
from pathlib import Path

import numpy as np

PAIR_JSD = 0.03             # bits: the seeds of an event disagree above this largest JSD ...
PAIR_DLNZ = 0.5             # ... or above this |Delta ln Z_exact|
JSD_FLAG = 0.05             # bits (50 millibits): a run's largest JSD against the LVK above this flags it
ESS_FLAG = 0.9              # the ESS fraction of the exact reweighting below this flags a run
COMPARISON_FLAGS = ("detector_left_out", "mc_rail")


def _read(folder):
    """The catalogue record, the exact reweighting and the comparison of a catalogue folder."""
    folder = Path(folder)
    read = lambda name: json.loads((folder / name).read_text()) if (folder / name).exists() else {}
    return read("catalogue.json").get("events", {}), read("exact.json"), read("comparison.json")


def seed_pair(run_1, run_2):
    """The largest JSD [bits] between the exact-reweighted posteriors of two runs over the headline parameters, and
    its parameter."""
    from .compare import PARAMS, exact_draws, js_divergence, largest

    a, b = exact_draws(run_1), exact_draws(run_2)
    return largest({k: js_divergence(a[k], b[k], k) for k in PARAMS})


def releases(revision=None):
    """The release of each event of the dataset (``events.csv``)."""
    from .catalogue import events_of
    from .data import REVISION

    return {r["event"]: r["release"] for r in events_of(None, revision or REVISION)}


def summary_rows(seed_1, seed_2, root=".", release=None, log=None):
    """One row per event of the two seeds of a catalogue (their folders, compared with ``gwsl catalogue compare``):
    for each seed i the largest JSD against the LVK after the exact reweighting (``jsd<i>``, its parameter
    ``worst<i>``), before it (``jsd_before<i>``), the ESS fraction (``ess<i>``), ``dlnz<i>`` and ln Z_exact
    (``lnz<i>``), t_total and the path of the run; the floor, the LVK ESS, the SNR, the LVK's precession, our and the
    LVK's M_c ranges, the comparison's flags and errors of seed 1; and the seed pair (``pair``, ``pair_worst``,
    ``dlnz_seeds``) and where the M_c prior came from (``mc_source``)."""
    root = Path(root)
    release = release if release is not None else releases()
    data = {1: _read(seed_1), 2: _read(seed_2)}
    events = sorted(set(data[1][2]) | set(data[2][2]))
    rows = []
    for e in events:
        r = {"event": e, "release": release.get(e, "?")}
        for i in (1, 2):
            catalogue, exact, comparison = data[i]
            v, c = comparison.get(e, {}), catalogue.get(e, {})
            r[f"ok{i}"] = "error" not in v and "jsd_after_max" in v
            r[f"jsd{i}"] = v.get("jsd_after_max")
            r[f"worst{i}"] = v.get("jsd_after_worst")
            r[f"jsd_before{i}"] = v.get("jsd_before_max")
            r[f"ess{i}"] = v.get("ess_fraction")
            r[f"dlnz{i}"] = v.get("dlnz")
            r[f"lnz{i}"] = (exact.get(e) or {}).get("log_evidence_exact")
            r[f"t_total{i}"] = c.get("time_total")
            r[f"path{i}"] = c.get("path")
            if i == 1:
                r.update(floor=v.get("floor_max"), lvk_ess=v.get("lvk_ess"), snr=v.get("snr"),
                         lvk_precession=v.get("lvk_precession"), mc=v.get("mc_prior"), lvk_mc=v.get("lvk_mc"),
                         flags=v.get("flags"), error=v.get("error") or v.get("exact_error"))
        if r["ok1"] and r["ok2"]:
            r["pair"], r["pair_worst"] = seed_pair(root / r["path1"], root / r["path2"])
            r["dlnz_seeds"] = (abs(r["lnz1"] - r["lnz2"]) if r["lnz1"] is not None and r["lnz2"] is not None
                               else None)
        else:
            r["pair"], r["dlnz_seeds"] = None, None
        mc = r.get("mc")
        r["mc_source"] = ("lvk" if mc and r.get("lvk_mc") and np.allclose(mc, r["lvk_mc"]) else "search") if mc else "?"
        rows.append(r)
        if log is not None:
            log(f"{e}: JSD {r['jsd1']} / {r['jsd2']}, pair {r['pair']}, dlnZ seeds {r['dlnz_seeds']}")
    return rows


def disagree(pair, dlnz_seeds):
    """Whether the two seeds of an event disagree (the rule of escalation)."""
    return pair > PAIR_JSD or (dlnz_seeds or 0) > PAIR_DLNZ


def to_escalate(rows):
    """The events whose seeds were both compared and disagree."""
    return [r["event"] for r in rows if r["ok1"] and r["ok2"] and disagree(r["pair"], r["dlnz_seeds"])]


def escalation_rows(rows, batches, root="."):
    """One row per escalated event: the default seeds' numbers from ``rows`` (``summary_rows``) and those of the
    escalated seeds (``esc_``), with their seed pair. ``batches`` are folders holding ``seed1`` and ``seed2``, each
    compared; ``batch`` is the name of the folder."""
    root = Path(root)
    base = {r["event"]: r for r in rows}
    out = []
    for batch in batches:
        batch = Path(batch)
        data = {i: _read(batch / f"seed{i}") for i in (1, 2)}
        for e in sorted(data[1][2]):
            b = base[e]
            r = {"event": e, "release": b["release"], "batch": batch.name, "jsd1": b["jsd1"], "jsd2": b["jsd2"],
                 "pair": b["pair"], "dlnz_seeds": b["dlnz_seeds"], "lnz1": b["lnz1"], "lnz2": b["lnz2"],
                 "t1": b["t_total1"], "t2": b["t_total2"]}
            for i in (1, 2):
                catalogue, _, comparison = data[i]
                v = comparison[e]
                r[f"esc_jsd{i}"], r[f"esc_worst{i}"] = v.get("jsd_after_max"), v.get("jsd_after_worst")
                r[f"esc_ess{i}"], r[f"esc_dlnz{i}"] = v.get("ess_fraction"), v.get("dlnz")
                r[f"esc_lnz{i}"], r[f"esc_t{i}"] = v.get("log_evidence_exact"), catalogue[e]["time_total"]
                r[f"esc_path{i}"] = catalogue[e]["path"]
            r["esc_pair"], r["esc_pair_worst"] = seed_pair(root / r["esc_path1"], root / r["esc_path2"])
            r["esc_dlnz_seeds"] = abs(r["esc_lnz1"] - r["esc_lnz2"])
            out.append(r)
    return out


def chosen(ess, ess_escalated=None):
    """The run chosen for an event: "seed1", or "seed1-escalated" if the event was escalated, unless the escalated run
    has an ESS fraction below 0.9 and the default not."""
    if ess_escalated is not None and not (ess_escalated < ESS_FLAG <= ess):
        return "seed1-escalated"
    return "seed1"


def run_flags(comparison):
    """The flags of a run from its comparison with the LVK (``gwsl.compare.compare_run``)."""
    flags = []
    if comparison["jsd_after_max"] > JSD_FLAG:
        flags.append("jsd>50mbit")
    if comparison["ess_fraction"] < ESS_FLAG:
        flags.append("ess<0.9")
    return flags + [f for f in COMPARISON_FLAGS if f in (comparison.get("flags") or "").split()]


def decisions(seed_1, seed_2, escalated=()):
    """For each event, the flags of each of its runs (``seed1``, ``seed2``, ``seed1-escalated``,
    ``seed2-escalated``), their largest JSD against the LVK and its parameter, and the chosen run (``chosen``)."""
    runs = {"seed1": _read(seed_1)[2], "seed2": _read(seed_2)[2]}
    for i in (1, 2):
        runs[f"seed{i}-escalated"] = {}
        for batch in escalated:
            runs[f"seed{i}-escalated"].update(_read(Path(batch) / f"seed{i}")[2])
    out = {}
    for e in sorted(set(runs["seed1"]) | set(runs["seed2"])):
        record = {"runs": {}}
        for name, comparison in runs.items():
            v = comparison.get(e)
            if v is None or "error" in v or "jsd_after_max" not in v:
                continue
            record["runs"][name] = {"jsd_max": v["jsd_after_max"], "jsd_param": v["jsd_after_worst"],
                                    "ess_fraction": v["ess_fraction"], "flags": run_flags(v)}
        if "seed1" in record["runs"]:
            esc = record["runs"].get("seed1-escalated")
            record["chosen"] = chosen(record["runs"]["seed1"]["ess_fraction"], esc and esc["ess_fraction"])
            record["flags"] = record["runs"][record["chosen"]]["flags"]
        out[e] = record
    return out


# ------------------------------------------------------------------------------------------------ the tables
def _q(x, p):
    return float(np.quantile(x, p)) if len(x) else float("nan")


def _dist(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    return f"n {len(x)}, median {_q(x, .5):.3f}, 90% {_q(x, .9):.3f}, max {x.max():.3f}" if len(x) else "none"


def summary_markdown(rows, escalation, choice, title="Catalogue"):
    """The summary of a catalogue as markdown: by release, the seed pair, the ESS, dlnZ, the worst events, the
    escalation and the chosen runs."""
    fm = lambda v, f=".3f": "" if v is None else format(v, f)
    ok = [r for r in rows if r["ok1"] and r["ok2"]]
    releases_ = sorted({r["release"] for r in rows})
    L = [f"# {title}", "", (f"{len(rows)} events; both seeds compared: {len(ok)}. Headline JSD: our posterior after the "
         "exact reweighting against the LVK samples reweighted to our prior (max over M_c, q, chi_eff, chi_p, d_L, "
         f"theta_jn, ra, dec). Flag: > {1e3 * JSD_FLAG:.0f} millibits."), "",
         "## By release", "", "| release | events | flagged s1 | flagged s2 | median max JSD s1 | s2 |",
         "|---|---|---|---|---|---|"]
    for k in releases_ + [None]:
        rr = [r for r in rows if k is None or r["release"] == k]
        n = [sum(1 for r in rr if (r[f"jsd{i}"] or 0) > JSD_FLAG) for i in (1, 2)]
        m = [_q([r[f"jsd{i}"] for r in rr if r[f"jsd{i}"] is not None], .5) for i in (1, 2)]
        L.append(f"| {k or 'all'} | {len(rr)} | {n[0]} | {n[1]} | {m[0]:.4f} | {m[1]:.4f} |")
    pair, dz = [r["pair"] for r in ok], [r["dlnz_seeds"] for r in ok]
    L += ["", "## Seed pair", "", f"- max JSD: {_dist(pair)}; > {PAIR_JSD}: {sum(p > PAIR_JSD for p in pair)}",
          (f"- |ln Z_exact(1) - ln Z_exact(2)|: {_dist(dz)}; > {PAIR_DLNZ}: "
          f"{sum(1 for v in dz if v is not None and v > PAIR_DLNZ)}")]
    for i in (1, 2):
        ess = [r[f"ess{i}"] for r in rows if r[f"ess{i}"] is not None]
        L.append(f"- exact-reweighting ESS fraction, seed {i}: {_dist(ess)}; < {ESS_FLAG}: "
                 f"{sum(v < ESS_FLAG for v in ess)}")
        d = [r[f"dlnz{i}"] for r in rows if r[f"dlnz{i}"] is not None]
        L.append(f"- dlnZ against the LVK, seed {i}: n {len(d)}, median {_q(d, .5):+.3f}, 16-84% "
                 f"[{_q(d, .16):+.3f}, {_q(d, .84):+.3f}], |dlnZ| > 1: {sum(abs(v) > 1 for v in d)}")
    L += ["", "## Escalation", "", f"Seed pair > {PAIR_JSD} bits or |dlnZ seeds| > {PAIR_DLNZ}: "
          + " ".join(to_escalate(rows)), "",
          "| event | batch | JSD s1 / s2 | pair | dlnZ seeds | JSD s1 / s2 escalated | pair | dlnZ seeds | ESS |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in escalation:
        L.append(f"| {r['event']} | {r['batch']} | {fm(r['jsd1'])} / {fm(r['jsd2'])} | {fm(r['pair'])} | "
                 f"{fm(r['dlnz_seeds'], '.2f')} | {fm(r['esc_jsd1'])} / {fm(r['esc_jsd2'])} | {fm(r['esc_pair'])} | "
                 f"{fm(r['esc_dlnz_seeds'], '.2f')} | {fm(r['esc_ess1'], '.2f')} / {fm(r['esc_ess2'], '.2f')} |")
    flagged = {e: c for e, c in choice.items() if c.get("flags")}
    L += ["", "## Chosen runs", "", (f"{sum(c.get('chosen') == 'seed1-escalated' for c in choice.values())} escalated "
          f"runs chosen; {len(flagged)} chosen runs flagged:"), ""]
    L += [f"- {e} ({c['chosen']}): {', '.join(c['flags'])}, {1e3 * c['runs'][c['chosen']]['jsd_max']:.1f} millibits in "
          f"{c['runs'][c['chosen']]['jsd_param']}" for e, c in flagged.items()]
    bad = [r for r in rows if not (r["ok1"] and r["ok2"])]
    if bad:
        L += ["", "## Not compared on both seeds", ""] + [f"- {r['event']}: {r.get('error')}" for r in bad]
    return "\n".join(L) + "\n"


def summarise(seed_1, seed_2, escalated=(), out=None, root=".", title="Catalogue", log=None):
    """Write the summary of a catalogue to ``out``: ``summary_rows.json`` (``summary_rows``), ``escalate.txt``,
    ``escalation_rows.json`` (``escalation_rows``), ``decisions.json`` (``decisions``) and ``summary.md``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(seed_1, seed_2, root, log=log)
    (out / "summary_rows.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")
    (out / "escalate.txt").write_text("".join(e + "\n" for e in to_escalate(rows)))
    escalation = escalation_rows(rows, escalated, root)
    (out / "escalation_rows.json").write_text(json.dumps(escalation, indent=1, default=float) + "\n")
    choice = decisions(seed_1, seed_2, escalated)
    (out / "decisions.json").write_text(json.dumps(choice, indent=1, default=float) + "\n")
    (out / "summary.md").write_text(summary_markdown(rows, escalation, choice, title))
    return rows, escalation, choice
