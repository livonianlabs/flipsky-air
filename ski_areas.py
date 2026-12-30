"""The world's ski areas for FlipSky's My mountains: name, place, the heights of the bottom and the top, lifts, km of runs.

usage: ski_areas.py <out.tsv> [--csv ski_areas.csv]
  Takes OpenSkiData's CSV (tiles.openskimap.org/csv/ski_areas.csv, built daily from OpenStreetMap and Skimap.org), by
  hand about once a year. Kept: working downhill areas with a name, a lift and heights. Left out: indoor halls and dry
  slopes, the big unions of ski passes (Ski amadé: 240 lifts over 60 km), one listed twice (the same name within 5 km,
  or the same slopes: within 1.5 km with the same heights; the one with more runs stays).

Data from OpenSkiData / OpenSkiMap.org, © OpenStreetMap contributors (ODbL), Skimap.org, Who's On First, © Mapterhorn.
The list written here is a derived database under the ODbL as well.
"""
import csv
import io
import math
import re
import sys
import unicodedata
import urllib.request

URL = 'https://tiles.openskimap.org/csv/ski_areas.csv'
INDOOR = re.compile(r'indoor|snow ?world|snow ?dome|snow ?planet|skihalle|ski ?hall|dry ?slope|ski ?dubai|chill factor|snozone|montana snowcenter|mttc', re.I)


# The Latin names the world knows, where the source has another language's.
KNOWN = {'Буковель': 'Bukovel', 'Драгобрат': 'Drahobrat'}


def latin(s):
    return all('LATIN' in unicodedata.name(c, '') for c in s if c.isalpha())


def names(raw):
    """OpenSkiData joins a place's names with commas, the local one first: (the local name, a Latin one or '')."""
    parts = [p.strip() for p in raw.split(',') if p.strip()]
    if not parts:
        return '', ''
    name = parts[0]
    # "Mt Grand View (Mtグランビュースキー場)", "Nevados de Chillán (Formerly Termas de Chillán)": without the brackets.
    name = re.sub(r'\s*\([^)]*\)\s*$', '', name) or name
    return name, '' if latin(name) else KNOWN.get(name) or next((p for p in parts[1:] if latin(p)), '')


def km(a, b, c, d):
    return math.hypot((a - c) * 111.2, ((b - d + 180) % 360 - 180) * 111.2 * math.cos(math.radians(a)))


def pick(rows):
    out = []
    for r in rows:
        if r['status'] != 'operating' or r['has_downhill'] != 'yes' or not r['lift_count'] or not r['min_elevation_m']:
            continue
        name, en = names(r['name'])
        lo, hi, lifts = int(r['min_elevation_m']), int(r['max_elevation_m']), int(r['lift_count'])
        if not name or len(name) > 60 or hi - lo < 20 or lifts > 150 or INDOOR.search(r['name']):
            continue
        out.append(dict(id=r['id'][:8], name=name, en=en, lat=round(float(r['lat']), 4), lon=round(float(r['lng']), 4), lo=lo, hi=hi,
                        lifts=lifts, km=int(float(r['downhill_distance_km'] or 0))))
    out.sort(key=lambda x: (-x['km'], -x['lifts'], x['id']))
    kept, cells, ids = [], {}, set()
    for x in out:
        c = (math.floor(x['lat'] * 10), math.floor(x['lon'] * 10))
        near = [y for i in range(-1, 2) for j in range(-1, 2) for y in cells.get((c[0] + i, c[1] + j), [])]
        if any((d := km(x['lat'], x['lon'], y['lat'], y['lon'])) < 5 and y['name'].lower() == x['name'].lower()
               or d < 1.5 and abs(y['lo'] - x['lo']) <= 15 and abs(y['hi'] - x['hi']) <= 15 for y in near) or x['id'] in ids:
            continue
        ids.add(x['id'])
        kept.append(x)
        cells.setdefault(c, []).append(x)
    return kept


def main():
    a = sys.argv[1:]
    if '--csv' in a:
        text = open(a[a.index('--csv') + 1], encoding='utf-8').read()
    else:
        text = urllib.request.urlopen(urllib.request.Request(URL, headers={'User-Agent': 'FlipSky data job (github.com/livonianlabs)'}), timeout=120).read().decode('utf-8')
    kept = pick(csv.DictReader(io.StringIO(text)))
    with open(a[0], 'w', encoding='utf-8', newline='\n') as f:
        f.write('# Data from OpenSkiData / OpenSkiMap.org, © OpenStreetMap contributors (ODbL), Skimap.org, Who\'s On First, © Mapterhorn\n')
        for x in kept:
            f.write('\t'.join(str(x[k]).replace('\t', ' ') for k in ('id', 'name', 'en', 'lat', 'lon', 'lo', 'hi', 'lifts', 'km')) + '\n')
    print(len(kept), 'ski areas')


if __name__ == '__main__':
    main()
