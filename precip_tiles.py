"""Precipitation for FlipSky's map, finer than MET Norway's points: how much falls each hour and the air's temperature
(rain or snow), cut into tiles the app downloads.

usage: precip_tiles.py <out dir> [--only eu|world]
  Europe: DWD's ICON-EU (opendata.dwd.de, about 7 km, on ICON's own grid since 2026-12, regridded here to 0.0625°),
    the newest run out, hourly for 72 hours
    -> <out>/pe/<lat>_<lon>.bin.gz, 5° tiles.
  The world: ECMWF's open data IFS (data.ecmwf.int, 0.25°, CC BY 4.0), the newest 00 UTC run, every 3 hours for 6 days
    -> <out>/pw/<lat>_<lon>.bin.gz, 5° tiles.

Tiles in sea_motion.py's 'SM' format, two fields (the world's three):
  the hour's precipitation as round(sqrt(mm/h) × 40) (0.1 mm/h -> 13, 1 -> 40, 10 -> 126, up to about 40 mm/h);
  the air's temperature at 2 m as round((°C + 60) × 2);
  the world's only: sea-level pressure as round((hPa - 940) × 2) (940 to 1067 hPa);
  the world's only: the risk of thunder, 0-100 (q_thunder: the most-unstable CAPE and the convective precipitation).
A step holds what fell in the hours up to it (an hour for ICON-EU, three for IFS), as an hourly rate.

Sources: Deutscher Wetterdienst (DWD) open data; ECMWF open data, CC BY 4.0.
"""
import datetime as dt
import json
import os
import sys
import time
import urllib.request

import numpy as np

from sea_motion import write_tiles

UA = {'User-Agent': 'FlipSky data job (github.com/livonianlabs)'}
DWD = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p'
ECMWF = 'https://data.ecmwf.int/forecasts'


def get(url, rng=None):
    """With retries and a short timeout: one reset connection or stalled range mustn't lose the world's layer."""
    for n in range(6):
        try:
            h = dict(UA)
            if rng:
                h['Range'] = 'bytes=%d-%d' % rng
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60).read()
        except Exception as e:
            if n == 5 or getattr(e, 'code', None) == 404:
                raise
            print('retry', url[-40:], rng, e, flush=True)
            time.sleep(5 * (n + 1))


def decode(msg):
    """(values [lat south->north, lon west->east], lat, lon) of one GRIB message."""
    import eccodes
    h = eccodes.codes_new_from_message(msg)
    try:
        nj, ni = eccodes.codes_get(h, 'Nj'), eccodes.codes_get(h, 'Ni')
        lat0 = eccodes.codes_get(h, 'latitudeOfFirstGridPointInDegrees')
        lon0 = eccodes.codes_get(h, 'longitudeOfFirstGridPointInDegrees')
        dj = eccodes.codes_get(h, 'jDirectionIncrementInDegrees')
        di = eccodes.codes_get(h, 'iDirectionIncrementInDegrees')
        up = eccodes.codes_get(h, 'jScansPositively') == 1
        v = eccodes.codes_get_values(h).reshape(nj, ni).astype(np.float32)
        missing = eccodes.codes_get(h, 'missingValue')
    finally:
        eccodes.codes_release(h)
    v[v == missing] = np.nan
    lat = lat0 + (1 if up else -1) * np.arange(nj) * dj
    lon = (lon0 + np.arange(ni) * di + 180) % 360 - 180
    la_o, lo_o = np.argsort(lat), np.argsort(lon)
    return v[la_o][:, lo_o], lat[la_o], lon[lo_o]


def q_rate(mm_h):
    return np.where(np.isfinite(mm_h), np.clip(np.round(np.sqrt(np.clip(mm_h, 0, None)) * 40), 0, 254), 255).astype(np.uint8)


def q_temp(c):
    return np.where(np.isfinite(c), np.clip(np.round((c + 60) * 2), 0, 254), 255).astype(np.uint8)


def q_pres(hpa):
    return np.where(np.isfinite(hpa), np.clip(np.round((hpa - 940) * 2), 0, 254), 255).astype(np.uint8)


def q_thunder(cape, conv):
    """The risk of thunder, 0-100: the air's instability (most-unstable CAPE, J/kg, full at 1500) times the showers
    it already makes (convective precipitation, mm/h, full at 1). No showers or no instability: no thunder."""
    a = np.clip((np.nan_to_num(cape) - 100) / 1400, 0, 1)
    b = np.clip(np.nan_to_num(conv) / 1.0, 0, 1)
    return np.round(np.sqrt(a * b) * 100).astype(np.uint8)


def unix_h(t):
    return int(t.replace(tzinfo=dt.timezone.utc).timestamp() // 3600)


def europe(out):
    """ICON-EU's newest run: accumulated precipitation and 2 m temperature, hourly to 72 h.
    Since 2026-12-06 DWD publishes it only on ICON's triangular grid (v1/m/icon-eu/p/<VAR>/r/<run>/s/PT<h>H00M.grib2,
    cell centres in CLAT/CLON): each cell of the old 0.0625° grid takes its nearest ICON cell."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)

    def url(var, run, step):
        return f'{DWD}/{var}/r/{run:%Y-%m-%dT%H}%3A00/s/PT{step:03d}H00M.grib2'

    run = None
    for back in range(3, 27, 3):
        t = now - dt.timedelta(hours=back)
        t = t.replace(hour=t.hour // 6 * 6)
        try:
            urllib.request.urlopen(urllib.request.Request(url('TOT_PREC', t, 72), headers=UA, method='HEAD'), timeout=60)
            run = t
            break
        except Exception:
            continue
    if run is None:
        raise SystemExit('no ICON-EU run found')

    def values(var, step):
        import eccodes
        h = eccodes.codes_new_from_message(get(url(var, run, step)))
        try:
            v = eccodes.codes_get_values(h).astype(np.float32)
            v[v == eccodes.codes_get(h, 'missingValue')] = np.nan
        finally:
            eccodes.codes_release(h)
        return v

    from scipy.spatial import cKDTree
    clat, clon = np.radians(values('CLAT', 0)), np.radians(values('CLON', 0))
    xyz = lambda la, lo: np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    lat = (29.5 + 0.0625 * np.arange(657)).astype(np.float64)
    lon = (-23.5 + 0.0625 * np.arange(1377)).astype(np.float64)
    la, lo = np.meshgrid(np.radians(lat), np.radians(lon), indexing='ij')
    dist, idx = cKDTree(xyz(clat, clon)).query(xyz(la, lo).reshape(-1, 3))
    # Farther than about 8 km from any ICON-EU cell: outside its domain.
    outside = (dist > 8 / 6371).reshape(la.shape)
    idx = idx.reshape(la.shape)

    def field(var, step):
        g = values(var, step)[idx]
        g[outside] = np.nan
        return g

    prev = field('TOT_PREC', 0)
    rates, temps = [], []
    for s in range(1, 73):
        acc = field('TOT_PREC', s)
        rates.append(np.clip(acc - prev, 0, None))
        prev = acc
        temps.append(field('T_2M', s) - 273.15)
    r, t = np.stack(rates), np.stack(temps)
    n = write_tiles(os.path.join(out, 'pe'), 5, unix_h(run) + 1, 1, lat, lon, [q_rate(r), q_temp(t)])
    print('pe', run, n)
    return {'model': 'ICON-EU', 'run': run.isoformat(), 'tiles': n, 'shape': list(r.shape)}


def world(out):
    """IFS's newest 00 UTC run: precipitation and 2 m temperature every 3 hours to 144 h (by byte ranges)."""
    today = dt.datetime.now(dt.timezone.utc).date()
    for d in (today, today - dt.timedelta(days=1)):
        s = d.strftime('%Y%m%d')
        try:
            get(f'{ECMWF}/{s}/00z/ifs/0p25/oper/{s}000000-144h-oper-fc.index')
            break
        except Exception as e:
            print('no IFS run', s, e)
    else:
        raise SystemExit('no IFS run found')
    run = dt.datetime(d.year, d.month, d.day)

    def fields(step):
        base = f'{ECMWF}/{s}/00z/ifs/0p25/oper/{s}000000-{step}h-oper-fc'
        rows = [json.loads(l) for l in get(base + '.index').decode().splitlines() if l.strip()]
        out = {}
        for r in rows:
            if r.get('param') in ('tp', '2t', 'msl', 'cp', 'mucape') and r.get('param') not in out:
                out[r['param']] = decode(get(base + '.grib2', (r['_offset'], r['_offset'] + r['_length'] - 1)))
        return out

    f0 = fields(0)
    prev = f0['tp'][0]
    prev_cp = f0['cp'][0]
    rates, temps, press, storms = [], [], [], []
    lat = lon = None
    for step in range(3, 145, 3):
        f = fields(step)
        (acc, lat, lon), (t2, _, _), (msl, _, _) = f['tp'], f['2t'], f['msl']
        rates.append(np.clip(acc - prev, 0, None) * 1000 / 3)
        prev = acc
        temps.append(t2 - 273.15)
        press.append(msl / 100)
        cp = f['cp'][0]
        storms.append(q_thunder(f['mucape'][0], np.clip(cp - prev_cp, 0, None) * 1000 / 3))
        prev_cp = cp
    r, t, pr = np.stack(rates), np.stack(temps), np.stack(press)
    n = write_tiles(os.path.join(out, 'pw'), 5, unix_h(run) + 3, 3, lat, lon, [q_rate(r), q_temp(t), q_pres(pr), np.stack(storms)])
    print('pw', run, n)
    return {'model': 'ECMWF IFS', 'run': run.isoformat(), 'tiles': n, 'shape': list(r.shape)}


def main():
    args = sys.argv[1:]
    out = args[0]
    only = args[args.index('--only') + 1] if '--only' in args else None
    summary = {}
    for name, fn in (('eu', europe), ('world', world)):
        if only not in (None, name):
            continue
        try:
            summary[name] = fn(out)
        except BaseException as e:
            print(name, 'failed:', e)
    with open(os.path.join(out, 'precip.json'), 'w') as f:
        json.dump({'sets': summary, 'source': 'DWD ICON-EU open data; ECMWF open data (CC BY 4.0)'}, f, indent=1)


if __name__ == '__main__':
    main()
