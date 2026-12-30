"""Snow and weather at every ski area, for a week ahead, at its bottom and its top (FlipSky's My mountains).

usage: ski.py <out dir> [--areas ski/areas.tsv]
  Once a day from DWD's ICON global 00 UTC run (13 km, open data). In the mountains the model's nearest point is often in
  the wrong valley: each area's bottom and top take instead the five points within 40 km closest to them in height
  (a km of distance counts as 5 m). Checked 2026-12-29 against 256 Austrian stations (GeoSphere): the snow lying is off
  by 6 cm on average so, by 17 cm with the nearest point; above 1000 m by 17 cm (nearest: 40 cm above 1200 m).

  -> <out>/ski/<lat>_<lon>.json, 2° squares: {"d": the first day, "r": [[id, name, latin name, lat, lon, bottom m, top m,
     lifts, km of runs, snow lying at the bottom cm, at the top cm, [new snow at the top, cm, the last 7 days, yesterday
     last; null: not known], then for 7 days from "d" on: [new snow at the top cm], [°C at the top by day], [°C at the
     bottom by day], [strongest gust at the top m/s], [cloud %], [rain at the bottom mm]], …]}
  -> <out>/ski/hist.json, what fell each day (the day's own run), for the next days' "last 7 days"; <out>/ski/all.zip:
     the job's later runs on the same day take it back from the site instead of fetching half a GB again.
  -> <out>/ski/names.json, [[id, name, latin name, lat, lon], …], the biggest first: to find one by its name.
  Days are the area's own (by its longitude); "by day" is 9 to 16 o'clock.

Source: Deutscher Wetterdienst (DWD), ICON open data. Ski areas: see ski_areas.py (ODbL).
"""
import datetime as dt
import io
import json
import math
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

UA = {'User-Agent': 'FlipSky data job (github.com/livonianlabs)'}
DWD = 'https://opendata.dwd.de/weather/nwp/v1/m/icon/p'
SITE = 'https://livonianlabs.github.io/flipsky-air/ski'
DAYS = 7
LAPSE = .0065
SKY = list(range(0, 79, 3)) + list(range(84, 181, 6))
FALL = list(range(0, 181, 6))


def get(url, tries=5):
    for n in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception as e:
            if n == tries - 1 or getattr(e, 'code', None) == 404:
                raise
            time.sleep(4 * (n + 1))


def values(run, var, step):
    import eccodes
    h = eccodes.codes_new_from_message(get(f'{DWD}/{var}/r/{run:%Y-%m-%dT%H}%3A00/s/PT{step:03d}H00M.grib2'))
    try:
        v = eccodes.codes_get_values(h).astype(np.float32)
        v[v == np.float32(eccodes.codes_get(h, 'missingValue'))] = np.nan
    finally:
        eccodes.codes_release(h)
    return v


def xyz(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def nearest_in_height(tree, points, height, at, alt, reach=40.0, n=5, per_km=5.0):
    """For each place: the [n] points within [reach] km closest to its height (a km away counts [per_km] m), and their weights."""
    idx, w = np.zeros((len(at), n), np.int64), np.zeros((len(at), n))
    for i, (q, z) in enumerate(zip(at, alt)):
        j = np.array(tree.query_ball_point(q, reach / 6371.0))
        if len(j) < n:
            j = tree.query(q, n)[1]
        cost = np.abs(height[j] - z) + per_km * np.linalg.norm(points[j] - q, axis=1) * 6371.0
        k = np.argsort(cost)[:n]
        idx[i], w[i] = j[k], 1 / (50 + cost[k])
    return idx, w / w.sum(1, keepdims=True)


def by_day(steps, series, lon, how, lo=9, hi=16):
    """[steps][areas] -> [areas][DAYS]: [how] (np.nanmean, np.nanmax) of the steps from [lo] to [hi] o'clock of each local day."""
    out = np.full((series.shape[1], DAYS), np.nan)
    local = np.asarray(steps)[:, None] + np.asarray(lon)[None, :] / 15.0
    for d in range(DAYS):
        m = (local >= d * 24 + lo) & (local <= d * 24 + hi)
        ok = m.any(0)
        out[ok, d] = how(np.where(m, series, np.nan)[:, ok], axis=0)
    return out


def per_day(steps, total, lon):
    """[steps][areas] running totals -> [areas][DAYS]: what each local day adds (the first from the run's start, if the day began before)."""
    out = np.full((total.shape[1], DAYS), np.nan)
    for i, lo in enumerate(lon):
        edges = np.arange(DAYS + 1) * 24 - lo / 15.0
        t = np.interp(np.clip(edges, 0, None), steps, total[:, i])
        out[i] = np.clip(np.diff(t), 0, None)
        out[i][edges[:-1] > steps[-1] - 12] = np.nan
    return out


def areas(path):
    rows = []
    for l in open(path, encoding='utf-8'):
        if not l.startswith('#') and l.strip():
            p = l.rstrip('\n').split('\t')
            rows.append([p[0], p[1], p[2], float(p[3]), float(p[4]), int(p[5]), int(p[6]), int(p[7]), int(p[8])])
    return rows


def num(v, digits=0):
    if v is None or not np.isfinite(v):
        return None
    r = round(float(v), digits)
    return int(r) if digits == 0 else r


def squares(rows):
    out = {}
    for r in rows:
        out.setdefault(f'{math.floor(r[3] / 2) * 2}_{math.floor(r[4] / 2) * 2}', []).append(r)
    return out


def published(name):
    try:
        return get(f'{SITE}/{name}', tries=2)
    except Exception as e:
        print('not on the site yet:', name, e)
        return None


def main():
    a = sys.argv[1:]
    out = os.path.join(a[0], 'ski')
    here = areas(a[a.index('--areas') + 1] if '--areas' in a else 'ski/areas.tsv')
    os.makedirs(out, exist_ok=True)
    today = dt.datetime.now(dt.timezone.utc).date()
    run = None
    for day in (today, today - dt.timedelta(days=1)):
        t = dt.datetime(day.year, day.month, day.day)
        try:
            urllib.request.urlopen(urllib.request.Request(f'{DWD}/T_2M/r/{t:%Y-%m-%dT%H}%3A00/s/PT180H00M.grib2', headers=UA, method='HEAD'), timeout=60)
            run = t
            break
        except Exception:
            continue
    hist = json.loads(published('hist.json') or b'{}')
    if run is None or f'{run:%Y-%m-%d}' in hist:
        z = published('all.zip')
        if z:
            zipfile.ZipFile(io.BytesIO(z)).extractall(out)
            open(os.path.join(out, 'all.zip'), 'wb').write(z)
            return print('kept as published', run)
    if run is None:
        raise SystemExit('no ICON run found')

    from scipy.spatial import cKDTree
    lat, lon, height = (values(run, v, 0) for v in ('CLAT', 'CLON', 'HSURF'))
    # Only the points around the areas (3 million in the world).
    la, lo = np.array([r[3] for r in here]), np.array([r[4] for r in here])
    at = xyz(la, lo)
    near = cKDTree(at).query(xyz(lat, lon), distance_upper_bound=60 / 6371.0)[0] < 1
    lat, lon, height = lat[near], lon[near], height[near]
    points = xyz(lat, lon)
    tree = cKDTree(points)
    base, top = (np.array([r[k] for r in here], float) for k in (5, 6))
    bi, bw = nearest_in_height(tree, points, height, at, base)
    ti, tw = nearest_in_height(tree, points, height, at, top)

    def fetch(job):
        var, step = job
        # Gusts are the hour's strongest: none for the run's first moment.
        v = values(run, var, max(step, 1) if var == 'VMAX_10M' else step)[near]
        return job, (v[bi] * bw).sum(1), (v[ti] * tw).sum(1)

    jobs = [('H_SNOW', 0)] + [(v, s) for v in ('T_2M', 'VMAX_10M', 'CLCT') for s in SKY] + [(v, s) for v in ('SNOW_GSP', 'SNOW_CON', 'TOT_PREC') for s in FALL]
    with ThreadPoolExecutor(8) as pool:
        got = {j: (b, t) for j, b, t in pool.map(fetch, jobs)}
    series = lambda var, steps, k: np.stack([got[(var, s)][k] for s in steps])

    # The points' own height isn't quite the area's: the rest by the usual 0.65° a hundred metres.
    t_top = by_day(SKY, series('T_2M', SKY, 1) - 273.15, lo, np.nanmean) + LAPSE * ((height[ti] * tw).sum(1) - top)[:, None]
    t_base = by_day(SKY, series('T_2M', SKY, 0) - 273.15, lo, np.nanmean) + LAPSE * ((height[bi] * bw).sum(1) - base)[:, None]
    gust = by_day(SKY, series('VMAX_10M', SKY, 1), lo, np.nanmax, 8, 17)
    cloud = by_day(SKY, series('CLCT', SKY, 1), lo, np.nanmean)
    # A mm of water makes about a cm of new snow.
    snow = per_day(FALL, series('SNOW_GSP', FALL, 1) + series('SNOW_CON', FALL, 1), lo)
    rain = per_day(FALL, np.clip(series('TOT_PREC', FALL, 0) - series('SNOW_GSP', FALL, 0) - series('SNOW_CON', FALL, 0), 0, None), lo)
    lying_b, lying_t = got[('H_SNOW', 0)][0] * 100, got[('H_SNOW', 0)][1] * 100
    # The top's points can be another hill's, with less snow than the valley's: no less than at the bottom.
    lying_t = np.maximum(lying_t, lying_b)

    day0 = run.date()
    past = [str(day0 - dt.timedelta(days=k)) for k in range(7, 0, -1)]
    rows = []
    for i, r in enumerate(here):
        rows.append(r + [num(lying_b[i]), num(lying_t[i]), [hist.get(d, {}).get(r[0], 0) if d in hist else None for d in past]] +
                    [[num(v) for v in f[i]] for f in (snow, t_top, t_base, gust, cloud, rain)])
    # Zeroes are left out of the history.
    hist = {d: v for d, v in hist.items() if d in past}
    hist[str(day0)] = {r[0]: num(snow[i, 0]) for i, r in enumerate(here) if num(snow[i, 0])}
    files = {f'{k}.json': json.dumps({'d': str(day0), 'r': v}, ensure_ascii=False, separators=(',', ':')) for k, v in squares(rows).items()}
    files['names.json'] = json.dumps([r[:5] for r in here], ensure_ascii=False, separators=(',', ':'))
    files['hist.json'] = json.dumps(hist, separators=(',', ':'))
    with zipfile.ZipFile(os.path.join(out, 'all.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            open(os.path.join(out, name), 'w', encoding='utf-8').write(text)
            z.writestr(name, text)
    print('ski', run, len(rows), 'areas', len(files) - 2, 'squares')


if __name__ == '__main__':
    main()
