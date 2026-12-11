"""ECMWF's 2 m temperature for the places where the app blends it with MET Norway's (CC BY 4.0).

usage: ecmwf_t2.py <out dir>
  Takes the latest 00 UTC IFS run of data.ecmwf.int (0.25°): 2t at steps 3 … 72 h every 3 h, fetched by byte ranges
  from each step's index, and writes <out>/t2/<lat>_<lon>.bin.gz, 5-degree tiles, only over REGIONS. In our ten days of
  checks (flipsky-stats, 2026-11-30..12-10) MET was about 1.2° too warm in Riga, Tallinn and Vilnius, and the plain
  mean of MET and ECMWF was off by 0.92° against the airports where MET alone was off by 1.28°.

Tile format (little-endian), gzipped:
  'T2' 1, int32 base (Unix hours of the run), uint8 steps, uint8 every (hours; step i is at base + every*(i+1)),
  uint8 rows, uint8 cols, float32 lat of row 0, float32 lon of col 0, float32 step (rows go north, cols east),
  then int16 [steps][rows][cols]: temperature in 0.1 °C, -32768 = no data.

Source: ECMWF open data (www.ecmwf.int), CC BY 4.0.
"""
import datetime as dt
import gzip
import json
import os
import struct
import sys

import numpy as np

from ecmwf_gust import HOST, get, run_day

EVERY = 3
STEPS = 24  # 3-72 h
# (lat from, lat to, lon from, lon to): the Baltic states.
REGIONS = [(53.5, 60.0, 20.5, 28.5)]


def main():
    out = os.path.join(sys.argv[1], 't2')
    import eccodes
    day = run_day()
    s = day.strftime('%Y%m%d')
    fields = []
    lat0 = lon0 = step = None
    for i in range(STEPS):
        h = EVERY * (i + 1)
        base = f'{HOST}/{s}/00z/ifs/0p25/oper/{s}000000-{h}h-oper-fc'
        rows = [json.loads(l) for l in get(base + '.index').decode().splitlines() if l.strip()]
        r = next((x for x in rows if x['param'] == '2t'), None)
        if r is None:
            fields.append(None)
            continue
        g = eccodes.codes_new_from_message(get(base + '.grib2', (r['_offset'], r['_offset'] + r['_length'] - 1)))
        nj, ni = eccodes.codes_get(g, 'Nj'), eccodes.codes_get(g, 'Ni')
        lat0 = eccodes.codes_get(g, 'latitudeOfFirstGridPointInDegrees')
        lon0 = eccodes.codes_get(g, 'longitudeOfFirstGridPointInDegrees')
        step = eccodes.codes_get(g, 'iDirectionIncrementInDegrees')
        fields.append(eccodes.codes_get_values(g).reshape(nj, ni) - 273.15)
        eccodes.codes_release(g)
    shape = next(f.shape for f in fields if f is not None)
    a = np.stack([f if f is not None else np.full(shape, np.nan) for f in fields])
    lat = lat0 - np.arange(a.shape[1]) * step
    lon = (lon0 + np.arange(a.shape[2]) * step + 180) % 360 - 180
    la_o, lo_o = np.argsort(lat), np.argsort(lon)
    lat, lon, a = lat[la_o], lon[lo_o], a[:, la_o][:, :, lo_o]
    q = np.where(np.isfinite(a), np.clip(np.round(a * 10), -32767, 32767), -32768).astype('<i2')
    base_h = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() // 3600)
    os.makedirs(out, exist_ok=True)
    tiles = {(la, lo) for a0, a1, o0, o1 in REGIONS
             for la in range(int(np.floor(a0 / 5) * 5), int(a1), 5) for lo in range(int(np.floor(o0 / 5) * 5), int(o1), 5)}
    for la, lo in sorted(tiles):
        rr = np.nonzero((lat >= la) & (lat < la + 5))[0]
        cc = np.nonzero((lon >= lo) & (lon < lo + 5))[0]
        block = q[:, rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
        head = b'T2' + struct.pack('<BiBBBBfff', 1, base_h, block.shape[0], EVERY, block.shape[1], block.shape[2],
                                   float(lat[rr[0]]), float(lon[cc[0]]), float(step))
        with gzip.open(os.path.join(out, f'{la}_{lo}.bin.gz'), 'wb', compresslevel=9) as f:
            f.write(head + block.tobytes())
    print('t2', day, 'steps', len(fields), 'tiles', sorted(tiles))


if __name__ == '__main__':
    main()
