"""How sure the forecast is, by day, for the whole world: the spread of ECMWF's open 51-member ensemble (CC BY 4.0).

usage: ecmwf_spread.py <out dir>
  Takes the latest 00 UTC ensemble's "ep" file of data.ecmwf.int (0.25°): the ensemble standard deviation (type es) of
  the temperature at 850 hPa and of the sea-level pressure, every 6 hours to 240 h, fetched by byte ranges from its
  index. Each 24-hour window (0-24, 12-36 … 216-240 h, as ecmwf_rain.py) gets the mean of its five spreads. Writes
  <out>/cf/<lat>_<lon>.bin.gz, 5-degree tiles. When the members agree the day is forecast with confidence; when they
  scatter, it isn't. The app makes the level of it (with the chance of rain near 50 % as a doubt of its own).

Tile format (little-endian), gzipped:
  'CF' 1, int32 base (Unix hours of the run), uint8 windows (window i is base+12i … base+12i+24 h),
  uint8 rows, uint8 cols, float32 lat of row 0, float32 lon of col 0, float32 step (rows go north, cols east),
  then uint8 [windows][rows][cols][2]: the temperature's spread in 0.05 K and the pressure's in 0.1 hPa, 255 = no data.

Source: ECMWF open data (www.ecmwf.int), CC BY 4.0.
"""
import gzip
import json
import os
import struct
import sys
import datetime as dt

import numpy as np

import urllib.request

from ecmwf_rain import UA, latest


def get(url, rng=None):
    """A short timeout and retries: a range that stalls is asked again rather than waited on for minutes."""
    for n in range(6):
        try:
            h = dict(UA)
            if rng:
                h['Range'] = 'bytes=%d-%d' % rng
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=40).read()
        except Exception as e:
            if n == 5:
                raise
            print('retry', rng, e, flush=True)


STEPS = range(0, 241, 6)


def main():
    out = os.path.join(sys.argv[1], 'cf')
    import eccodes
    day, base, index = latest()
    rows = [json.loads(l) for l in index.splitlines() if l.strip()]
    want = {}
    for r in rows:
        if r.get('type') != 'es' or not r['step'].isdigit() or int(r['step']) not in STEPS:
            continue
        if r['param'] == 't' and r.get('levelist') == '850':
            want[('t', int(r['step']))] = r
        elif r['param'] == 'msl':
            want[('p', int(r['step']))] = r
    fields = {}
    lat0 = lon0 = step = None
    for key, r in sorted(want.items(), key=lambda kv: kv[0][1]):
        msg = get(base + '.grib2', (r['_offset'], r['_offset'] + r['_length'] - 1))
        h = eccodes.codes_new_from_message(msg)
        nj, ni = eccodes.codes_get(h, 'Nj'), eccodes.codes_get(h, 'Ni')
        lat0 = eccodes.codes_get(h, 'latitudeOfFirstGridPointInDegrees')
        lon0 = eccodes.codes_get(h, 'longitudeOfFirstGridPointInDegrees')
        step = eccodes.codes_get(h, 'iDirectionIncrementInDegrees')
        v = eccodes.codes_get_values(h).reshape(nj, ni)
        eccodes.codes_release(h)
        fields[key] = v / 100.0 if key[0] == 'p' else v  # msl in Pa
    wins = []
    for i in range(19):
        ss = [s for s in STEPS if 12 * i <= s <= 12 * i + 24]
        t = [fields[('t', s)] for s in ss if ('t', s) in fields]
        p = [fields[('p', s)] for s in ss if ('p', s) in fields]
        if len(t) < 3 or len(p) < 3:
            break
        wins.append((np.mean(t, axis=0), np.mean(p, axis=0)))
    if not wins:
        raise SystemExit('no spread windows')
    a = np.stack([np.stack(w, axis=-1) for w in wins])  # windows, lat (north to south), lon, 2
    lat = lat0 - np.arange(a.shape[1]) * step
    lon = (lon0 + np.arange(a.shape[2]) * step + 180) % 360 - 180
    la_o, lo_o = np.argsort(lat), np.argsort(lon)
    lat, lon, a = lat[la_o], lon[lo_o], a[:, la_o][:, :, lo_o]
    scale = np.array([20.0, 10.0])
    q = np.where(np.isfinite(a), np.clip(np.round(a * scale), 0, 254), 255).astype(np.uint8)
    base_h = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() // 3600)
    os.makedirs(out, exist_ok=True)
    count = 0
    for la in range(-90, 90, 5):
        rr = np.nonzero((lat >= la) & (lat < la + 5))[0]
        if len(rr) == 0:
            continue
        for lo in range(-180, 180, 5):
            cc = np.nonzero((lon >= lo) & (lon < lo + 5))[0]
            if len(cc) == 0:
                continue
            block = q[:, rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
            head = b'CF' + struct.pack('<BiBBBfff', 1, base_h, block.shape[0], block.shape[1], block.shape[2],
                                       float(lat[rr[0]]), float(lon[cc[0]]), float(step))
            with gzip.open(os.path.join(out, f'{la}_{lo}.bin.gz'), 'wb', compresslevel=9) as f:
                f.write(head + block.tobytes())
            count += 1
    print('spread', day, 'windows', len(wins), 'tiles', count)


if __name__ == '__main__':
    main()
