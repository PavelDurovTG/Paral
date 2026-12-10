"""Synthetic jacketed CSTR A -> B. Units: min, m3, kmol, K, kJ, bar."""
import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd

CLASSES = {0: 'normal', 1: 'leak', 2: 'catalyst_poisoning',
           3: 'cooling_failure', 4: 'blockage_unknown'}
FEATURES = ['temperature_reactor_c', 'temperature_coolant_c', 'pressure_bar',
            'delta_pressure_bar', 'flow_in_m3_min', 'flow_out_m3_min',
            'concentration_b_kmol_m3', 'level_m']

SENSOR_NOISE = np.array([0.25, 0.20, 0.003, 0.012, 0.0015, 0.0015, 0.015, 0.005])
V_REF, AREA, RHO, CP = 1.5, 1.0, 1000., 4.0
CV = RHO * CP
V_J, DH, EA_R = 0.30, 65000., 6500.
R_PIPE, R_PUMP = 35., 15.
LEVEL_KP, LEVEL_KI = 2.3, .035
GAS_PRESSURE = 1.15


def make_runs(rng, n_train, n_val, n_test, n_unknown):
    pairs = [(c, s) for c in range(4) for s, n in
             [('train', n_train), ('val', n_val), ('test', n_test)] for _ in range(n)]
    pairs += [(4, 'test')] * n_unknown
    rng.shuffle(pairs)
    n = len(pairs)
    c = np.array([p[0] for p in pairs]); split = [p[1] for p in pairs]
    onset = np.where(c == 0, np.inf, rng.uniform(30, 65, n))
    strength = rng.uniform(.30, 1., n)
    tau = rng.uniform(4., 15., n)
    meta = pd.DataFrame({'run_id': np.arange(n), 'split': split, 'fault_class': c,
                         'fault_name': [CLASSES[x] for x in c],
                         'fault_onset_min': np.where(c == 0, np.nan, onset),
                         'fault_strength': np.where(c == 0, 0, strength),
                         'fault_tau_min': np.where(c == 0, np.nan, tau)})
    p = dict(c=c, onset=onset, strength=strength, tau=tau,
             fin=rng.uniform(.105, .135, n), cin=rng.uniform(1.75, 2.25, n),
             tin=rng.uniform(333., 343., n), tjin=rng.uniform(293., 303., n),
             fj=rng.uniform(.20, .30, n), ua=rng.uniform(350., 490., n),
             kref=rng.uniform(.48, .72, n), vref=rng.uniform(1.43, 1.57, n),
             resistance=R_PIPE*rng.uniform(.88, 1.12, n))
    return meta, p


def fault_progress(t, p):
    return p['strength'] * (-np.expm1(-np.maximum(t-p['onset'], 0.)/p['tau']))


def process(t, x, p, disturbance):
    """Return state derivative and noise-free sensor values for all runs."""
    v, na, nb, tr, tj, level_integral = x.T
    ca, cb = na/v, nb/v
    c = p['c']; severity = fault_progress(t, p)
    fin = p['fin'] * (1 + disturbance[:, 0]); cin = p['cin'] * (1 + disturbance[:, 1])
    tin = p['tin'] + disturbance[:, 2]; tjin = p['tjin'] + disturbance[:, 3]
    fj = p['fj'] * (1 + disturbance[:, 4]) * (1 - .90*severity*(c == 3))
    activity = 1 - .92*severity*(c == 2)
    resistance = p['resistance'] * (1 + 2.5*severity*(c == 4))
    fleak = .50*p['fin']*severity*(c == 1)*np.sqrt(v/p['vref'])
    hydro = RHO*9.81*(v/AREA)/1e5
    hydro_ref = RHO*9.81*(p['vref']/AREA)/1e5
    level_error = v-p['vref']
    head_request = ((p['resistance']+R_PUMP)*p['fin']**2-hydro_ref
                    + LEVEL_KP*level_error + level_integral)
    pump_head = np.clip(head_request, .03, 2.5)
    saturated = ((head_request <= .03) & (level_error < 0)
                 | (head_request >= 2.5) & (level_error > 0))
    dintegral = np.where(saturated, 0., LEVEL_KI*level_error)
    fout = np.sqrt((pump_head+hydro)/(resistance+R_PUMP))
    k = p['kref']*np.exp(EA_R*(1/350. - 1/tr))*activity
    rate = k*na
    heat = p['ua']*(tr-tj)
    total_out = fout+fleak
    dv = fin-total_out
    dna = fin*cin-total_out*ca-rate
    dnb = -total_out*cb+rate
    dtr = (CV*fin*(tin-tr)+DH*rate-heat)/(CV*v)
    dtj = (CV*fj*(tjin-tj)+heat)/(CV*V_J)
    dx = np.column_stack((dv, dna, dnb, dtr, dtj, dintegral))
    sensors = np.column_stack((tr-273.15, tj-273.15, GAS_PRESSURE+hydro,
                               resistance*fout**2, fin, fout, cb, v/AREA))

    flux = np.column_stack((fin-total_out, fin*cin-total_out*(ca+cb)))
    return dx, sensors, flux


def rk4(t, x, h, p, disturbance):
    k1, _, r1 = process(t, x, p, disturbance)
    k2, _, r2 = process(t+h/2, x+h*k1/2, p, disturbance)
    k3, _, r3 = process(t+h/2, x+h*k2/2, p, disturbance)
    k4, _, r4 = process(t+h, x+h*k3, p, disturbance)
    return x+h*(k1+2*k2+2*k3+k4)/6, h*(r1+2*r2+2*r3+r4)/6


def save_database(path, df, meta):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        db_path = Path(temp) / path.name
        columns = ', '.join(f'{name} REAL NOT NULL' for name in FEATURES)
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute('PRAGMA foreign_keys = ON')
            db.execute('''CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY, split TEXT NOT NULL,
                fault_class INTEGER NOT NULL, fault_name TEXT NOT NULL,
                fault_onset_min REAL, fault_strength REAL NOT NULL, fault_tau_min REAL
            )''')
            db.execute(f'''CREATE TABLE samples (
                run_id INTEGER NOT NULL REFERENCES runs(run_id), time_min REAL NOT NULL,
                {columns}, label INTEGER NOT NULL, PRIMARY KEY (run_id, time_min)
            ) WITHOUT ROWID''')
            db.executemany('INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)',
                           meta.itertuples(index=False, name=None))
            samples = df[['run_id', 'time_min', *FEATURES, 'label']]
            placeholders = ', '.join('?' for _ in samples.columns)
            db.executemany(f'INSERT INTO samples VALUES ({placeholders})',
                           samples.itertuples(index=False, name=None))
        db_path.replace(path)


def generate(args):
    if min(args.n_train, args.n_val, args.n_test, args.n_unknown) < 1:
        raise ValueError('All scenario counts must be positive')
    rng = np.random.default_rng(args.seed)
    meta, p = make_runs(rng, args.n_train, args.n_val, args.n_test, args.n_unknown)
    n = len(meta); h = .25; sample_dt = .5; duration = 120.; warmup = 90.
    v = p['vref']
    x = np.column_stack((v, v*p['cin']*.18, v*p['cin']*.82,
                         np.full(n, 340.), np.full(n, 307.), np.zeros(n)))
    disturbance = np.zeros((n, 5)); sigma = np.array([.025,.025,.75,.55,.025])
    phi = np.exp(-h/3.)
    records = []
    initial_inventory = np.column_stack((x[:, 0], x[:, 1]+x[:, 2]))
    net_inflow = np.zeros_like(initial_inventory)
    max_residual = np.zeros(2)
    state_names = ['V_m3', 'N_A_kmol', 'N_B_kmol', 'T_K', 'T_j_K', 'pump_integral_bar']
    min_state = np.full(len(state_names), np.inf)
    max_state = np.full(len(state_names), -np.inf)
    for i in range(round((warmup+duration)/h)+1):
        t = -warmup+i*h
        disturbance = phi*disturbance+np.sqrt(1-phi**2)*sigma*rng.normal(size=disturbance.shape)
        if t >= 0 and i % round(sample_dt/h) == 0:
            _, clean, _ = process(t, x, p, disturbance)
            obs = clean + rng.normal(size=clean.shape)*SENSOR_NOISE
            if np.any(obs[:, 2:] <= 0):
                raise RuntimeError('Nonpositive measured sensor')
            frame = pd.DataFrame(obs, columns=FEATURES)
            frame.insert(0, 'time_min', t); frame.insert(0, 'run_id', meta.run_id)
            frame['label'] = np.where(t >= p['onset'], p['c'], 0)
            frame['split'] = meta['split']
            records.append(frame)
            min_state = np.minimum(min_state, x.min(axis=0)); max_state = np.maximum(max_state,x.max(axis=0))
        if t < duration:
            x, flux_integral = rk4(t, x, h, p, disturbance)
            net_inflow += flux_integral
            inventory = np.column_stack((x[:, 0], x[:, 1]+x[:, 2]))
            residual = np.abs(inventory - initial_inventory - net_inflow)
            max_residual = np.maximum(max_residual, residual.max(axis=0))
            if not np.isfinite(x).all() or np.any(x[:, :3] <= 0):
                raise RuntimeError(f'Nonphysical state at t={t}')
    df = pd.concat(records, ignore_index=True).sort_values(['run_id','time_min']).reset_index(drop=True)
    assert len(df) == n*(round(duration/sample_dt)+1)
    assert df.groupby('run_id')['split'].nunique().max() == 1
    assert not df.query("split != 'test'").label.eq(4).any()
    assert not df.duplicated(['run_id','time_min']).any()
    assert np.isfinite(df[FEATURES].to_numpy()).all()
    if np.any(max_residual > 1e-9):
        raise RuntimeError(f'Material balance failed: {max_residual}')
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    save_database(out/'reactor.sqlite', df, meta)
    if args.csv:
        df.to_csv(out/'reactor_data.csv', index=False, float_format='%.6f')
        meta.to_csv(out/'runs.csv', index=False, float_format='%.6f')
    report = dict(seed=args.seed, rows=len(df), runs=n, sample_interval_min=sample_dt,
                  integration_step_min=h, classes=CLASSES, features=FEATURES,
                  max_volume_balance_error_m3=float(max_residual[0]),
                  max_molar_balance_error_kmol=float(max_residual[1]),
                  state_min=dict(zip(state_names, min_state.tolist())),
                  state_max=dict(zip(state_names, max_state.tolist())),
                  rows_by_split_label=df.groupby(['split','label']).size().unstack(fill_value=0).to_dict(orient='index'),
                  runs_by_split_fault=meta.groupby(['split','fault_class']).size().unstack(fill_value=0).to_dict(orient='index'))
    (out/'generation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(df.groupby(['split','label']).size().unstack(fill_value=0)); print(f'{len(df):,} rows, {n} runs -> {out}')
    return df, meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--n-train',type=int,default=80)
    parser.add_argument('--n-val',type=int,default=20)
    parser.add_argument('--n-test',type=int,default=30)
    parser.add_argument('--n-unknown',type=int,default=30)
    parser.add_argument('--output',type=Path,default=Path('data'))
    parser.add_argument('--csv', action='store_true', help='Also export CSV files')
    generate(parser.parse_args())
