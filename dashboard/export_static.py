"""Export a static, GitHub Pages-friendly version of the hotspot dashboard to docs/.

GitHub cannot run the live Dash app (it needs a Python server), so this precomputes DBSCAN hotspots
(1 mile, all years) for each crash set and saves the Plotly maps as JSON for docs/index.html.
Run:  python dashboard/export_static.py
"""
import json
from pathlib import Path

import plotly.io as pio

import hotspot_dashboard as d

OUT = Path(__file__).resolve().parent.parent / 'docs'
(OUT / 'maps').mkdir(parents=True, exist_ok=True)
PERIOD, METHOD, EPS = 'all', 'dbscan', 1.0
TABLE = ['hotspot', 'crashes', 'deaths', 'county', 'main_road', 'span_mi', 'trend',
         'drinking_pct', 'drinking_ratio', 'speeding_pct', 'speeding_ratio']
meta = {}
for key, (label, *_rest) in d.CRASH_SETS.items():
    min_c = d.CRASH_SETS[key][4]
    pts, summary, statewide = d.find_hotspots(key, PERIOD, METHOD, EPS, min_c, False)
    fig = d.build_map(key, pts, summary)
    fig.update_layout(height=640)
    (OUT / 'maps' / f'{key}.json').write_text(pio.to_json(fig), encoding='utf8')
    rows = summary.sort_values('crashes', ascending=False).head(15)[TABLE].to_dict('records')
    meta[key] = dict(label=label, min=min_c, hotspots=len(summary), in_hotspot=int((pts.hotspot_no > 0).sum()),
                     total=len(pts), widest=float(summary.span_mi.max()) if len(summary) else 0,
                     statewide=statewide, rows=rows)
    print(key, len(summary), 'hotspots')
(OUT / 'maps' / 'meta.json').write_text(json.dumps(meta, default=float), encoding='utf8')
