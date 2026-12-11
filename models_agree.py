"""Do the world's forecast models agree, by day: ECMWF's IFS, NOAA's GFS and, over Europe, DWD's ICON-EU.

usage: models_agree.py <out dir>
  Takes each model's newest 00 UTC run (ECMWF open data, CC BY 4.0; NOAA GFS on AWS, public domain; DWD open data,
  CC BY 4.0), the 2 m temperature every 6 hours and the accumulated precipitation, on a 0.5-degree grid. Each 24-hour
  window (0-24, 12-36 … 216-240 h after ECMWF's run, as ecmwf_spread.py) gets each model's highest temperature of
  its five 6-hourly values and its precipitation over the window. A model whose run is a day older is lined up by
  its own hours. Writes <out>/ma/<lat>_<lon>.bin.gz, 5-degree tiles. The app reads the models' scatter beside the
  ensemble's (Confidence.kt): when ECMWF's members agree but GFS says otherwise, the day isn't sure either.

Tile format (little-endian), gzipped:
  'MA' 1, int32 base (Unix hours of ECMWF's run), uint8 windows (window i is base+12i … base+12i+24 h),
  uint8 models (0 ECMWF, 1 GFS, 2 ICON-EU), uint8 rows, uint8 cols, float32 lat of row 0, float32 lon of col 0,
  float32 step (rows go north, cols east), then uint8 [windows][rows][cols][models][2]: the highest temperature in
  0.5 °C from -60 °C, the precipitation as round(sqrt(mm) * 16); 255 = no data.
"""
import datetime as dt
import gzip
import os
import struct
import sys
import urllib.request

import numpy as np

from precip_tiles import UA, get, decode

ECMWF = 'https://data.ecmwf.int/forecasts'
GFS = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
DWD = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p'
STEPS = list(range(0, 241, 6))
WINDOWS = 19
# The output grid: 0.5 degrees, rows from the south pole north, cols from 180 W east.
LAT = -90 + 0.5 * np.arange(361)
LON = -180 + 0.5 * np.arange(720)


def q_temp(c):
    return np.where(np.isfinite(c), np.clip(np.round((c + 60) * 2), 0, 254), 255).astype(np.uint8)


def q_rain(mm):
    return np.where(np.isfinite(mm), np.clip(np.round(np.sqrt(np.clip(mm, 0, None)) * 16), 0, 254), 255).astype(np.uint8)


def exists(url):
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers=UA, method='HEAD'), timeout=60)
        return True
    except Exception:
        return False


def half(v, lat, lon):
    """A 0.25-degree global field (decode's order) on the 0.5-degree output grid."""
    i = np.searchsorted(lat, LAT)
    j = np.searchsorted(lon, LON)
    ok_i = (i < len(lat)) & (np.abs(lat[np.clip(i, 0, len(lat) - 1)] - LAT) < 1e-3)
    ok_j = (j < len(lon)) & (np.abs(lon[np.clip(j, 0, len(lon) - 1)] - LON) < 1e-3)
    g = v[np.clip(i, 0, len(lat) - 1)][:, np.clip(j, 0, len(lon) - 1)]
    g[~ok_i, :] = np.nan
    g[:, ~ok_j] = np.nan
    return g


def ecmwf():
    """{step: (temp °C, accumulated mm)} of IFS's newest 00 UTC run, and its day."""
    today = dt.datetime.now(dt.timezone.utc).date()
    for d in (today, today - dt.timedelta(days=1), today - dt.timedelta(days=2)):
        s = d.strftime('%Y%m%d')
        if exists(f'{ECMWF}/{s}/00z/ifs/0p25/oper/{s}000000-240h-oper-fc.index'):
            break
    else:
        raise SystemExit('no ECMWF run')
    import json
    out = {}
    for step in STEPS:
        base = f'{ECMWF}/{s}/00z/ifs/0p25/oper/{s}000000-{step}h-oper-fc'
        rows = [json.loads(l) for l in get(base + '.index').decode().splitlines() if l.strip()]
        f = {}
        for r in rows:
            if r.get('param') in ('2t', 'tp') and r.get('levtype') == 'sfc':
                v, lat, lon = decode(get(base + '.grib2', (r['_offset'], r['_offset'] + r['_length'] - 1)))
                f[r['param']] = half(v, lat, lon)
        if '2t' in f:
            out[step] = (f['2t'] - 273.15, f['tp'] * 1000 if 'tp' in f else (np.zeros_like(f['2t']) if step == 0 else None))
    print('ecmwf', d, len(out), flush=True)
    return d, out


def gfs(day):
    """The same for GFS's newest 00 UTC run up to [day], with its day."""
    for d in (day, day - dt.timedelta(days=1)):
        s = d.strftime('%Y%m%d')
        if exists(f'{GFS}/gfs.{s}/00/atmos/gfs.t00z.pgrb2.0p25.f240.idx'):
            break
    else:
        print('no GFS run')
        return day, {}
    out = {}
    for step in STEPS:
        base = f'{GFS}/gfs.{s}/00/atmos/gfs.t00z.pgrb2.0p25.f{step:03d}'
        lines = get(base + '.idx').decode().splitlines()
        offs = [int(l.split(':')[1]) for l in lines]
        f = {}
        for k, l in enumerate(lines):
            parts = l.split(':')
            what = parts[3] + ':' + parts[4] + ':' + parts[5]
            # The precipitation since the start: '0-126 hour acc', at whole days '0-5 day acc'.
            whole = what in (f'APCP:surface:0-{step} hour acc fcst', f'APCP:surface:0-{step // 24} day acc fcst') and (
                'hour' in what or step % 24 == 0)
            if what.startswith('TMP:2 m above ground:') or whole:
                end = offs[k + 1] - 1 if k + 1 < len(offs) else None
                msg = get(base, (offs[k], end)) if end else get(base, (offs[k], offs[k] + 10_000_000))
                v, lat, lon = decode(msg)
                f['t' if parts[3] == 'TMP' else 'p'] = half(v, lat, lon)
        if 't' in f:
            out[step] = (f['t'] - 273.15, f.get('p', np.zeros_like(f['t']) if step == 0 else None))
    print('gfs', d, len(out), flush=True)
    return d, out


def icon(day):
    """The same for ICON-EU's newest 00 UTC run up to [day] (to 120 h, Europe only), with its day."""
    def url(var, run, step):
        return f'{DWD}/{var}/r/{run:%Y-%m-%dT%H}%3A00/s/PT{step:03d}H00M.grib2'
    run = None
    for d in (day, day - dt.timedelta(days=1)):
        t = dt.datetime(d.year, d.month, d.day)
        if exists(url('T_2M', t, 120)):
            run = t
            break
    if run is None:
        print('no ICON-EU run')
        return day, {}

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
    la, lo = np.meshgrid(np.radians(LAT), np.radians(LON), indexing='ij')
    dist, idx = cKDTree(xyz(clat, clon)).query(xyz(la, lo).reshape(-1, 3))
    outside = (dist > 8 / 6371).reshape(la.shape)
    idx = idx.reshape(la.shape)

    def field(var, step):
        g = values(var, step)[idx]
        g[outside] = np.nan
        return g

    out = {}
    for step in [s for s in STEPS if s <= 120]:
        out[step] = (field('T_2M', step) - 273.15, field('TOT_PREC', step) if step else np.zeros(la.shape, np.float32))
    print('icon-eu', run.date(), len(out), flush=True)
    return run.date(), out


def windows(fields, lag):
    """Per window: (highest temperature, precipitation) of one model, its run [lag] hours before ECMWF's."""
    res = []
    for i in range(WINDOWS):
        a, b = 12 * i + lag, 12 * i + 24 + lag
        ts = [fields[s][0] for s in STEPS if a <= s <= b and s in fields]
        if len(ts) < 5 or a not in fields or b not in fields or fields[a][1] is None or fields[b][1] is None:
            res.append(None)
            continue
        res.append((np.max(ts, axis=0), np.clip(fields[b][1] - fields[a][1], 0, None)))
    return res


def main():
    out = os.path.join(sys.argv[1], 'ma')
    day, e = ecmwf()
    models = [windows(e, 0)]
    for fetch in (gfs, icon):
        try:
            d, f = fetch(day)
            models.append(windows(f, (day - d).days * 24))
        except Exception as ex:
            print('model failed', fetch.__name__, ex, flush=True)
            models.append([None] * WINDOWS)
    n = len(models)
    q = np.full((WINDOWS, len(LAT), len(LON), n, 2), 255, np.uint8)
    for m, ws in enumerate(models):
        for i, w in enumerate(ws):
            if w is not None:
                q[i, :, :, m, 0] = q_temp(w[0])
                q[i, :, :, m, 1] = q_rain(w[1])
    base_h = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() // 3600)
    os.makedirs(out, exist_ok=True)
    count = 0
    for la in range(-90, 90, 5):
        rr = np.nonzero((LAT >= la) & (LAT < la + 5))[0]
        for lo in range(-180, 180, 5):
            cc = np.nonzero((LON >= lo) & (LON < lo + 5))[0]
            block = q[:, rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
            head = b'MA' + struct.pack('<BiBBBBfff', 1, base_h, WINDOWS, n, block.shape[1], block.shape[2],
                                       float(LAT[rr[0]]), float(LON[cc[0]]), 0.5)
            with gzip.open(os.path.join(out, f'{la}_{lo}.bin.gz'), 'wb', compresslevel=9) as f:
                f.write(head + block.tobytes())
            count += 1
    print('agree', day, 'models', [sum(w is not None for w in ws) for ws in models], 'tiles', count)


if __name__ == '__main__':
    main()
