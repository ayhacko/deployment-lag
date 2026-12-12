"""Dwarkesh Patel's 'no internal/external gap' rule in the AI Futures Model (aifm-gap fork).
A model trained at s is released publicly at s+P and may do AI R&D from s+P+W.
Releases are snapshots every N days. A lab that never releases past a level can't use past it (cap)."""
import json, sys, logging
from datetime import date
sys.path.insert(0, 'gap_explorer'); sys.path.insert(0, '.')
import numpy as np, report_data as rd
from progress_model import Parameters, ProgressModel
from progress_model.time_series import generate_time_series_from_dict
import server
logging.disable(logging.CRITICAL)
START = rd.START; Y = 365.25
MS = rd.MS

def run(pid, **kw):
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    mp = {k: v for k, v in P.items() if k in server._KNOWN}; mp.update(kw)
    m = ProgressModel(Parameters(**mp), data); m.compute_progress_trajectory([2017.0, 2100.0], 0.0)
    return m

def policy(P=0, W=0, N=0, cap=None, ramp=None, prep=None):
    kw = dict(rnd_deployment_lag_start=START, rnd_deployment_lag_years=(P + W) / Y,
              rnd_deployment_release_interval_years=N / Y)
    if ramp:   # prep time that grows over time: [(date, P_days), ...]
        kw['rnd_deployment_lag_schedule'] = [[d, p + W] for d, p in ramp]
    if prep:   # prep time that grows with the capability of the model released: [[logE, P_days], ...]
        kw['rnd_deployment_prep_by_progress'] = prep
    if cap is not None: kw['rnd_deployment_progress_cap'] = cap
    return kw


def resolve_prep(prep_by, levels):
    """{'now'|milestone: days} -> [[logE, days], ...] for one parameter set.

    Points are kept in the order listed (lowest capability first). A point at or
    below an earlier one's capability replaces it: e.g. when AC is already passed
    at the rule start, 'now -> AC' collapses to the AC value from the start."""
    pts = []
    for name, days in prep_by.items():
        p = levels[name]
        while pts and pts[-1][0] >= p:
            pts.pop()
        pts.append([p, float(days)])
    return pts


def rnd_model_age(m, at):
    """Days between the frontier and the model doing R&D, at the given dates."""
    r = m.results; t = np.asarray(r['times']); p = np.asarray(r['progress'])
    dep = np.asarray(r['deployed_progress'] if r.get('deployed_progress') is not None else p)
    src = np.interp(dep, p, t)          # when the frontier was at the deployed model's capability
    return {k: (None if v is None else float((v - np.interp(v, t, src)) * Y)) for k, v in at.items()}

# lab attitudes: P = prep before public release (days), N = release cadence (days)
ATT = {
    'eager':     dict(P=14,  N=30,  label='Eager shipper (2-wk prep, monthly releases)'),
    'current':   dict(P=60,  N=90,  label='Current practice (2-mo prep, quarterly releases)'),
    'cautious':  dict(P=120, N=180, label='Cautious (4-mo prep, twice-yearly releases)'),
}
SCEN = [('Dario: 90-day gap from training (reference)', dict(W=90))]
for W in (14, 90):
    for k, a in ATT.items():
        SCEN.append((f"W={W}: {a['label']}", dict(P=a['P'], W=W, N=a['N'])))
for top, yrs in ((365, '1 yr'), (730, '2 yr')):   # how long prep finally grows to
    SCEN.append((f"W=90: Increasingly reluctant (prep 2 mo now -> {yrs} by 2029, quarterly)",
                 dict(W=90, N=90, ramp=[(START, 60), (2029.0, top)])))
    # capability-linked: prep depends on how capable the released model is (linear in progress between points)
    SCEN.append((f"W=90: Reluctant as models get capable (prep 2 mo at today's frontier -> {yrs} at AC, quarterly)",
                 dict(W=90, N=90, prep_by={'now': 60, 'AC': top})))
    SCEN.append((f"W=90: Reluctant as models get capable (prep 2 mo up to AC -> {yrs} at SAR, quarterly)",
                 dict(W=90, N=90, prep_by={'AC': 60, 'SAR': top})))
    SCEN.append((f"W=90: Reluctant as models get capable (prep 2 mo up to AC -> {yrs} at TED-AI, quarterly)",
                 dict(W=90, N=90, prep_by={'AC': 60, 'TED-AI': top})))
SCEN.append(("W=90: Current practice + never releases beyond SAR-level", dict(P=60, W=90, N=90, cap='SAR')))
SCEN.append(("W=90: Current practice + never releases beyond AC", dict(P=60, W=90, N=90, cap='AC')))

def dates(m):
    ms = m.results['milestones']
    return {k: (float(ms[v]['time']) if ms.get(v, {}).get('time') is not None else None) for k, v in MS.items()}

NAMES = {'daniel-08-16-26': "Daniel's median (preset daniel-08-16-26)",
         'q35-daniel-retuned': "Daniel, Q3.5 re-tuned (Q3.5 trajectory q35-daniel-retuned)",
         'eli-08-16-26': "Eli's median (preset eli-08-16-26)",
         'q35-near-ac-coding': "Fast example (Q3.5 trajectory q35-near-ac-coding)"}


def to_date(y):
    """Decimal year -> 'YYYY-MM-DD'."""
    import datetime as dt
    if y is None: return None
    year = int(y); start = dt.date(year, 1, 1)
    return (start + dt.timedelta(days=round((y - year) * (dt.date(year + 1, 1, 1) - start).days))).isoformat()


def readable(out):
    """Turn the raw results into an indented, self-describing structure."""
    def settings(s):
        r = {'public_deployment_days_before_rnd_use': s.get('W', 0),
             'prep_days_before_public_release': s.get('P', 0),
             'release_interval_days': s.get('N', 0) or 'continuous'}
        if 'ramp' in s:
            r['prep_days_before_public_release'] = {to_date(d): p for d, p in s['ramp']}
        if 'prep_by' in s:
            r['prep_days_before_public_release'] = {
                f"model at {'the rule-start frontier' if k == 'now' else k} capability": d for k, d in s['prep_by'].items()}
            r['prep_note'] = 'linear in progress (log effective compute) between the points, flat outside them'
        if 'cap' in s:
            r['never_releases_beyond'] = s['cap']
        if 'P' not in s and 'ramp' not in s and 'prep_by' not in s:   # Dario: gap counted from training
            r = {'gap_days_counted_from_training': s['W']}
        return r
    spec = dict(SCEN)
    return {
        'description': "Dwarkesh Patel's rule (a model may do AI R&D only after it has been publicly "
                       "deployed for a set period) in the AI Futures Model, aifm-gap fork. Each scenario "
                       "is compared with the model's no-rule baseline, where every new model is used "
                       "for R&D immediately.",
        'rule_starts': to_date(START),
        'units': {'delay_days': 'days later than the no-rule baseline (null: milestone not reached by 2100)',
                  'rnd_model_age_days_at_milestone': 'how far the model doing R&D trails the frontier, in days, '
                                                     'when the frontier reaches the milestone under the rule',
                  'dates': 'YYYY-MM-DD'},
        'parameter_sets': {
            NAMES.get(pid, pid): {
                'baseline_milestone_dates': {k: to_date(v) for k, v in w['baseline'].items()},
                'scenarios': [{'scenario': r['scenario'],
                               'settings': settings(spec[r['scenario']]),
                               'delay_days': {k: (None if v is None else round(v, 1)) for k, v in r['delay'].items()},
                               'milestone_dates': {k: to_date(v) for k, v in r['dates'].items()},
                               'rnd_model_age_days_at_milestone': {k: (None if v is None else round(v, 1))
                                                                   for k, v in r['age'].items()}}
                              for r in w['rows']]}
            for pid, w in out.items()}}


SERIES_GRID = np.round(np.arange(2025.0, 2045.0 + 1e-9, 0.02), 2)   # about weekly
SERIES_COLS = ['parameter_set', 'scenario', 'year', 'date',
               'frontier_progress_ooms', 'rnd_model_progress_ooms',
               'frontier_effective_compute_log10', 'rnd_model_effective_compute_log10',
               'rnd_model_age_days', 'frontier_ai_rnd_uplift', 'rnd_model_ai_rnd_uplift',
               'frontier_eci', 'rnd_model_eci']


# ECI anchor: Claude Fable 5.2, released 9 Nov 2026, ECI 173.5 (Epoch data, 19 Nov 2026 revision;
# 174 at launch). The model's own anchor (162 in late July 2026) runs ~6 points below it by November.
ECI_ANCHOR_YEAR, ECI_ANCHOR_SCORE = 2026 + (date(2026, 11, 9) - date(2026, 1, 1)).days / 365.25, 173.5


def eci_line(m):
    """ECI = a + k*progress. The model's ECI is an exact straight line in progress; k (ECI points
    per OOM) is kept from it, and a is re-anchored so the frontier scores ECI_ANCHOR_SCORE on
    ECI_ANCHOR_YEAR. That date is before the rule starts, so every scenario gets the same shift.
    This changes only the ECI numbers: ECI does not feed back into the simulation."""
    r = m.results; p = np.asarray(r['progress'])
    k, _ = np.polyfit(p, np.asarray(r['capability_ecis']), 1)
    a = ECI_ANCHOR_SCORE - k * float(np.interp(ECI_ANCHOR_YEAR, np.asarray(r['times']), p))
    return a, k


def series_rows(m, pset, scenario):
    """Capability over time for one run, on SERIES_GRID, as CSV rows."""
    r = m.results; t = np.asarray(r['times']); p = np.asarray(r['progress'])
    dep = np.asarray(r['deployed_progress'] if r.get('deployed_progress') is not None else p)
    ec = np.asarray(r['effective_compute']); shift = float(np.median(p - ec))   # display rebasing is a constant shift
    U = np.asarray(r['ai_sw_progress_mult_ref_present_day'])
    src = np.interp(dep, p, t)                       # when the frontier had the R&D model's capability
    g = SERIES_GRID
    fp, dp = np.interp(g, t, p), np.interp(g, t, dep)
    lnU = np.log(np.maximum(U, 1e-300))
    a, k = eci_line(m)
    rows = []
    for i, y in enumerate(g):
        rows.append([pset, scenario, f'{y:.2f}', to_date(float(y)),
                     f'{fp[i]:.5f}', f'{dp[i]:.5f}', f'{fp[i] - shift:.5f}', f'{dp[i] - shift:.5f}',
                     f'{max(0.0, (y - np.interp(y, t, src)) * Y):.1f}',
                     f'{np.exp(np.interp(fp[i], p, lnU)):.6g}', f'{np.exp(np.interp(dp[i], p, lnU)):.6g}',
                     f'{a + k * fp[i]:.3f}', f'{a + k * dp[i]:.3f}'])
    return rows


def milestone_rows(m, pset, scenario, d):
    r = m.results; t = np.asarray(r['times']); p = np.asarray(r['progress']); ec = np.asarray(r['effective_compute'])
    a, slope = eci_line(m)
    return [[pset, scenario, k, (f'{v:.4f}' if v else ''), to_date(v) or '',
             (f'{np.interp(v, t, p):.5f}' if v else ''), (f'{np.interp(v, t, ec):.5f}' if v else ''),
             (f'{a + slope * np.interp(v, t, p):.2f}' if v else '')]
            for k, v in d.items()]


def write_csv(path, header, rows):
    import csv
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


if __name__ == '__main__':
    stem = sys.argv[1][:-5] if sys.argv[1].endswith('.json') else sys.argv[1]
    series, marks = [], []
    out = {}
    for pid in sys.argv[2:] or ['daniel-08-16-26', 'q35-daniel-retuned', 'eli-08-16-26', 'q35-near-ac-coding']:
        base = run(pid); bd = dates(base)
        t = np.asarray(base.results['times']); p = np.asarray(base.results['progress'])
        # capability (progress) levels: milestone thresholds depend only on progress, so read them off the baseline
        levels = {'now': float(np.interp(START, t, p)), **{k: float(np.interp(v, t, p)) for k, v in bd.items() if v}}
        rows = []
        for name, s in SCEN:
            s = dict(s); cap = s.pop('cap', None); prep_by = s.pop('prep_by', None)
            if cap == 'SAR': cap = levels['SAR']
            prep = resolve_prep(prep_by, levels) if prep_by else None
            m = run(pid, **policy(cap=cap, prep=prep, **s)); d = dates(m)
            rows.append({'scenario': name, 'dates': d, 'age': rnd_model_age(m, d),
                         'delay': {k: (None if d[k] is None or bd[k] is None else (d[k] - bd[k]) * Y) for k in MS}})
            print(pid, name, {k: (None if v is None else round(v)) for k, v in rows[-1]['delay'].items()}, flush=True)
            series += series_rows(m, NAMES.get(pid, pid), name); marks += milestone_rows(m, NAMES.get(pid, pid), name, d)
        out[pid] = {'baseline': bd, 'rows': rows}
        series += series_rows(base, NAMES.get(pid, pid), 'No rule (baseline)')
        marks += milestone_rows(base, NAMES.get(pid, pid), 'No rule (baseline)', bd)
    with open(sys.argv[1], 'w') as f:
        json.dump(readable(out), f, indent=2, ensure_ascii=False)
    write_csv(stem + '_timeseries.csv', SERIES_COLS, series)
    write_csv(stem + '_milestones.csv', ['parameter_set', 'scenario', 'milestone', 'year', 'date',
                                         'frontier_progress_ooms', 'frontier_effective_compute_log10', 'frontier_eci'], marks)
