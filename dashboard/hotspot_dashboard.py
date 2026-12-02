"""Interactive hotspot dashboard for NC fatal crashes, 2015 to 2024 (DBSCAN and HDBSCAN).

Run:   ~/.venvs/ds/bin/python hotspot_dashboard.py      (or any Python with requirements.txt installed)
Open:  http://127.0.0.1:8050

Pick a crash set and a period, choose DBSCAN or HDBSCAN, then move the sliders. The map, the
summary numbers, the k-distance plot and the hotspot table recompute on every change.

What each control does
- Crash set: all fatal crashes, or only those with a drinking driver, speeding, a pedestrian or
  cyclist, a motorcycle or a large truck. Smaller sets start with a smaller minimum (3).
- Period: all ten years, 2015-2019 or 2020-2024.
- Method: DBSCAN uses one fixed distance everywhere, so dense city areas can chain into very wide
  clusters. HDBSCAN adapts to local density, so city and rural hotspots are found together.
- Distance (miles): DBSCAN's neighbour distance. Also the radius used to count "all fatal crashes
  here" around a hotspot in the drinking/speeding comparison, for both methods.
- Minimum crashes: DBSCAN min_samples, or HDBSCAN min_cluster_size.
- Weight by deaths (DBSCAN only): a crash with 3 deaths counts 3 times toward the minimum.

Traffic note: raw hotspot counts mostly follow traffic volume. The "x statewide" columns compare
the share of fatal crashes near a hotspot that involve drinking or speeding with the statewide
share, which does not depend on how busy the road is.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from scipy.spatial import ConvexHull, QhullError
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics.pairwise import haversine_distances
from sklearn.neighbors import BallTree

EARTH_MI = 3958.7613  # mean Earth radius in miles (6,371.0088 km)
KM_PER_MI = 1.609344
DATA_FILE = Path(__file__).resolve().parent.parent / 'data' / 'clean' / 'nc_crashes_2015_2024.csv'

# key -> (label, flag column or None for every crash, hotspot id prefix, colour, default minimum crashes)
CRASH_SETS = {
    'all': ('All fatal crashes', None, 'A', '#1f77b4', 5),
    'drinking': ('Drinking driver', 'DRINKING_DRIVER_INVOLVED', 'D', '#7b3294', 3),
    'speeding': ('Speeding', 'SPEEDING_INVOLVED', 'S', '#d95f02', 3),
    'ped': ('Pedestrian or cyclist', 'PED_CYCLIST_INVOLVED', 'P', '#1b9e77', 3),
    'moto': ('Motorcycle', 'MOTORCYCLE_INVOLVED', 'M', '#e7298a', 3),
    'truck': ('Large truck', 'LARGE_TRUCK_INVOLVED', 'T', '#66a61e', 3),
}
# key -> (label, first year, last year): all years, the two halves, then each single year
PERIODS = {'all': ('All years (2015-2024)', 2015, 2024), 'early': ('2015-2019', 2015, 2019),
           'late': ('2020-2024', 2020, 2024)}
PERIODS.update({str(y): (str(y), y, y) for y in range(2015, 2025)})
METHODS = {'dbscan': 'DBSCAN (fixed distance)', 'hdbscan': 'HDBSCAN (adapts to density)'}
DEFAULT_SET, DEFAULT_PERIOD, DEFAULT_METHOD, DEFAULT_EPS_MI = 'all', 'all', 'dbscan', 1.0
HIGHLIGHT_RATIO = 1.5  # table cells at or above this many times the statewide share are highlighted
PALETTE = px.colors.qualitative.Dark24
NC_CENTER = dict(lat=35.2, lon=-79.9)

# State outline: US Census Bureau cartographic boundary file, 2023, 1:500,000.
BOUNDARY_FILE = Path(__file__).with_name('nc_boundary.geojson')
NC_BOUNDARY = json.loads(BOUNDARY_FILE.read_text())
# Everything outside North Carolina: a world-sized rectangle with the state cut out as holes.
OUTSIDE_NC = {
    'type': 'Feature', 'properties': {},
    'geometry': {
        'type': 'Polygon',
        'coordinates': [[[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]]]
                       + [polygon[0] for polygon in NC_BOUNDARY['geometry']['coordinates']],
    },
}
# How far the map can be panned or zoomed out: the state plus a margin.
NC_VIEW_LIMITS = dict(west=-90.0, east=-70.0, south=30.0, north=40.0)
MAP_BACKGROUND = '#ffffff'

COLUMNS = ['YEAR', 'MONTHNAME', 'HOURNAME', 'COUNTYNAME', 'TWAY_ID', 'LATITUDE', 'LONGITUD', 'FATALS',
           'DRINKING_DRIVER_INVOLVED', 'SPEEDING_INVOLVED', 'PED_CYCLIST_INVOLVED', 'MOTORCYCLE_INVOLVED',
           'LARGE_TRUCK_INVOLVED']

# Route numbers are written several ways ("I-40", "I-40 E", "I-40 RAMP", "SR-51MATTHEWS TOWNSHIP PKWY").
# Keep the route type and number, plus business/alternate/bypass/truck routes, which are separate roads.
ROUTE_RE = re.compile(r'^(I|US|SR|NC|SSR|CR)[\s-]*0*(\d+)(?:\s*(BUS|ALT|BYP|TRUCK|TRK)\b)?')


def road_key(name):
    if pd.isna(name):
        return 'Unknown road'
    s = re.sub(r'\s+', ' ', str(name).upper().strip())
    m = ROUTE_RE.match(s)
    if m:
        return f'{m.group(1)}-{m.group(2)}' + (f' {m.group(3)}' if m.group(3) else '')
    return s


crashes = pd.read_csv(DATA_FILE, usecols=COLUMNS, low_memory=False)
geo = crashes.dropna(subset=['LATITUDE', 'LONGITUD']).reset_index(drop=True)
geo['county'] = geo.COUNTYNAME.str.split(' (', regex=False).str[0].str.title()
geo['road'] = geo.TWAY_ID.map(road_key)


def period_mask(period):
    _, first, last = PERIODS[period]
    return geo.YEAR.between(first, last)


@lru_cache(maxsize=8)
def period_tree(period):
    """All fatal crashes in the period, and a haversine tree over them for 'nearby' counts."""
    base = geo[period_mask(period)].reset_index(drop=True)
    return base, BallTree(np.radians(base[['LATITUDE', 'LONGITUD']].to_numpy()), metric='haversine')


def span_mi(lat_lon_rad):
    """Distance in miles between the two furthest points of a hotspot."""
    if len(lat_lon_rad) > 300:
        # The furthest pair always lies on the convex hull, which keeps big hotspots cheap.
        lat, lon = lat_lon_rad[:, 0], lat_lon_rad[:, 1]
        flat = np.column_stack([lon * np.cos(lat.mean()), lat])
        try:
            lat_lon_rad = lat_lon_rad[ConvexHull(flat).vertices]
        except QhullError:
            pass
    return float(haversine_distances(lat_lon_rad).max() * EARTH_MI)


def crash_points(set_key, period):
    flag_col = CRASH_SETS[set_key][1]
    base, _ = period_tree(period)
    return (base if flag_col is None else base[base[flag_col] == 1]).copy()


@lru_cache(maxsize=256)
def find_hotspots(set_key, period, method, eps_mi, min_crashes, weighted):
    """Cluster the crashes and return (crashes with a hotspot label, one row per hotspot, statewide shares)."""
    _, flag_col, prefix, _, _ = CRASH_SETS[set_key]
    base, base_tree = period_tree(period)
    pts = crash_points(set_key, period)
    X = np.radians(pts[['LATITUDE', 'LONGITUD']].to_numpy())
    if method == 'hdbscan':
        labels = HDBSCAN(min_cluster_size=min_crashes, metric='haversine', algorithm='ball_tree',
                         copy=True).fit_predict(X)
    else:
        weights = pts.FATALS.to_numpy(dtype=float) if weighted else None
        labels = DBSCAN(eps=eps_mi / EARTH_MI, min_samples=min_crashes, metric='haversine',
                        algorithm='ball_tree').fit_predict(X, sample_weight=weights)

    # Renumber so hotspot 1 is the largest; ties keep the algorithm's own order.
    sizes = pd.Series(labels[labels >= 0]).value_counts().rename_axis('label').reset_index(name='n')
    sizes = sizes.sort_values(['n', 'label'], ascending=[False, True])
    rank = {int(old): new for new, old in enumerate(sizes['label'], start=1)}
    pts['hotspot_no'] = [rank.get(int(label), 0) for label in labels]
    pts['hotspot'] = np.where(pts.hotspot_no > 0, prefix + pts.hotspot_no.astype(str), '')

    statewide = {'drinking': base.DRINKING_DRIVER_INVOLVED.mean() * 100,
                 'speeding': base.SPEEDING_INVOLVED.mean() * 100}
    rows = []
    for number, group in pts[pts.hotspot_no > 0].groupby('hotspot_no'):
        Xg = np.radians(group[['LATITUDE', 'LONGITUD']].to_numpy())
        if flag_col is None:
            # The hotspot already contains every kind of fatal crash.
            area = group
        else:
            # Every fatal crash in the period, of any kind, within the distance of a hotspot crash.
            nearby = np.unique(np.concatenate(base_tree.query_radius(Xg, r=eps_mi / EARTH_MI)))
            area = base.iloc[nearby]
        roads = group.road.value_counts()
        early = int((group.YEAR <= 2019).sum())
        late = len(group) - early
        if period != 'all':
            trend = ''
        elif late >= 0.75 * len(group):
            trend = 'emerging'
        elif late <= 0.25 * len(group):
            trend = 'fading'
        else:
            trend = 'persistent'
        drinking_pct = area.DRINKING_DRIVER_INVOLVED.mean() * 100
        speeding_pct = area.SPEEDING_INVOLVED.mean() * 100
        rows.append({
            'hotspot': f'{prefix}{number}',
            'crashes': len(group),
            'deaths': int(group.FATALS.sum()),
            'county': group.county.mode()[0],
            'main_road': roads.index[0],
            'main_road_pct': round(roads.iloc[0] / len(group) * 100),
            'span_mi': round(span_mi(Xg), 1),
            'years_active': int(group.YEAR.nunique()),
            'n_2015_19': early,
            'n_2020_24': late,
            'trend': trend,
            'all_fatal': len(area),
            'drinking_pct': round(drinking_pct, 1),
            'drinking_ratio': round(drinking_pct / statewide['drinking'], 2),
            'speeding_pct': round(speeding_pct, 1),
            'speeding_ratio': round(speeding_pct / statewide['speeding'], 2),
            'lat': group.LATITUDE.mean(),
            'lon': group.LONGITUD.mean(),
        })
    summary = pd.DataFrame(rows, columns=['hotspot', 'crashes', 'deaths', 'county', 'main_road', 'main_road_pct',
                                          'span_mi', 'years_active', 'n_2015_19', 'n_2020_24', 'trend',
                                          'all_fatal', 'drinking_pct', 'drinking_ratio', 'speeding_pct',
                                          'speeding_ratio', 'lat', 'lon'])
    return pts, summary, statewide


@lru_cache(maxsize=64)
def k_distances(set_key, period, k):
    """Distance in miles from each crash to its k-th nearest crash (the crash itself counts as the 1st),
    sorted. This is the standard DBSCAN k-distance plot with k = min_samples."""
    pts = crash_points(set_key, period)
    X = np.radians(pts[['LATITUDE', 'LONGITUD']].to_numpy())
    k = min(k, len(X))
    dist, _ = BallTree(X, metric='haversine').query(X, k=k)
    return np.sort(dist[:, k - 1] * EARTH_MI)


def build_kdist(set_key, period, k, eps_mi, method):
    d = k_distances(set_key, period, k)
    colour = CRASH_SETS[set_key][3]
    fig = go.Figure(go.Scatter(x=np.arange(1, len(d) + 1), y=d, mode='lines', line=dict(color=colour, width=2),
                               name='k-distance', hovertemplate='%{y:.2f} mi<extra></extra>'))
    fig.add_hline(y=eps_mi, line=dict(color='#c0392b', dash='dash'),
                  annotation_text=f'distance setting {eps_mi:g} mi'
                                  + (' (not used by HDBSCAN)' if method == 'hdbscan' else ''),
                  annotation_position='top left')
    fig.add_hline(y=float(np.median(d)), line=dict(color='#7b8794', dash='dot'),
                  annotation_text=f'median {np.median(d):.2f} mi', annotation_position='bottom right')
    fig.update_layout(margin=dict(l=50, r=20, t=10, b=40), height=280, showlegend=False,
                      xaxis_title=f'crashes, sorted by distance to their k = {k} nearest crash',
                      yaxis_title='miles', yaxis=dict(range=[0, float(np.percentile(d, 98)) * 1.1]),
                      plot_bgcolor='#ffffff')
    fig.update_xaxes(gridcolor='#eef0f2')
    fig.update_yaxes(gridcolor='#eef0f2')
    return fig


CRASH_HOVER = ('%{customdata[0]}<br>%{customdata[1]} %{customdata[2]}, %{customdata[3]}<br>'
               'Road: %{customdata[4]}<br>County: %{customdata[5]}<br>Deaths: %{customdata[6]}<extra></extra>')


def crash_customdata(df, where):
    """Hover fields for crash dots. `where` is one string or a Series aligned with df."""
    return pd.DataFrame({'where': where, 'month': df.MONTHNAME, 'year': df.YEAR, 'hour': df.HOURNAME,
                         'road': df.TWAY_ID, 'county': df.county, 'deaths': df.FATALS},
                        index=df.index).to_numpy()


def build_map(set_key, pts, summary):
    label, _, _, colour, _ = CRASH_SETS[set_key]
    outside, inside = pts[pts.hotspot_no == 0], pts[pts.hotspot_no > 0]
    fig = go.Figure()
    fig.add_trace(go.Scattermap(
        lat=outside.LATITUDE.round(5), lon=outside.LONGITUD.round(5), mode='markers',
        marker=dict(size=5, color='#555555', opacity=0.3), name=f'Not in a hotspot ({len(outside):,})',
        customdata=crash_customdata(outside, 'Not in a hotspot'), hovertemplate=CRASH_HOVER))
    fig.add_trace(go.Scattermap(
        lat=summary.lat, lon=summary.lon, mode='markers', name=f'Hotspot centres ({len(summary):,})',
        marker=dict(size=np.clip(10 + 4 * np.sqrt(summary.crashes.to_numpy(dtype=float)), 12, 70),
                    color=colour, opacity=0.22),
        customdata=summary[['hotspot', 'crashes', 'deaths', 'county', 'main_road', 'span_mi', 'years_active',
                            'all_fatal', 'drinking_pct', 'speeding_pct', 'drinking_ratio', 'speeding_ratio',
                            'trend', 'main_road_pct']].to_numpy(),
        hovertemplate=('<b>Hotspot %{customdata[0]}</b> %{customdata[12]}<br>'
                       '%{customdata[1]} crashes, %{customdata[2]} deaths<br>'
                       '%{customdata[3]} County<br>'
                       'Main road: %{customdata[4]} (%{customdata[13]}% of its crashes)<br>'
                       'Spans %{customdata[5]} mi, active in %{customdata[6]} of 10 years<br>'
                       'Of %{customdata[7]} fatal crashes here: %{customdata[8]}% drinking driver '
                       '(%{customdata[10]}x statewide), %{customdata[9]}% speeding '
                       '(%{customdata[11]}x statewide)<extra></extra>')))
    fig.add_trace(go.Scattermap(
        lat=inside.LATITUDE.round(5), lon=inside.LONGITUD.round(5), mode='markers',
        marker=dict(size=8, color=[PALETTE[(n - 1) % len(PALETTE)] for n in inside.hotspot_no]),
        name=f'In a hotspot ({len(inside):,})',
        customdata=crash_customdata(inside, 'Hotspot ' + inside.hotspot), hovertemplate=CRASH_HOVER))
    fig.update_layout(
        map=dict(
            style='carto-positron', center=NC_CENTER, zoom=6.1, bounds=NC_VIEW_LIMITS,
            layers=[
                # Hide the base map outside North Carolina, then draw the state outline.
                dict(sourcetype='geojson', source=OUTSIDE_NC, type='fill', color=MAP_BACKGROUND, below='traces'),
                dict(sourcetype='geojson', source=NC_BOUNDARY, type='line', color='#7b8794',
                     line=dict(width=1), below='traces'),
            ]),
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation='h', y=0.99, x=0.01, bgcolor='rgba(255,255,255,0.85)'),
        uirevision='keep-view',  # keep the user's zoom and pan when the settings change
    )
    return fig


def stat_card(value, caption):
    return html.Div([html.Div(value, className='stat-value'), html.Div(caption, className='stat-caption')],
                    className='stat-card')


TABLE_COLUMNS = [
    ('hotspot', 'Hotspot'), ('crashes', 'Crashes'), ('deaths', 'Deaths'), ('county', 'County'),
    ('main_road', 'Main road'), ('main_road_pct', '% on main road'), ('span_mi', 'Span (miles)'),
    ('years_active', 'Years active'), ('n_2015_19', '2015-19'), ('n_2020_24', '2020-24'), ('trend', 'Trend'),
    ('all_fatal', 'All fatal crashes here'), ('drinking_pct', 'Drinking driver %'),
    ('drinking_ratio', 'Drinking x statewide'), ('speeding_pct', 'Speeding %'),
    ('speeding_ratio', 'Speeding x statewide'),
]
HIGHLIGHT = {'backgroundColor': '#fde2e1', 'fontWeight': '600'}

app = Dash(__name__, title='NC fatal crash hotspots')

app.index_string = '''<!DOCTYPE html>
<html>
<head>
{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
  body { margin: 0; font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color: #1f2933;
         background: #f4f5f7; }
  .page { max-width: 1400px; margin: 0 auto; padding: 16px 20px 32px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .lede { margin: 0 0 14px; color: #52606d; font-size: 14px; }
  .panel { background: #fff; border: 1px solid #e1e4e8; border-radius: 8px; padding: 14px 18px; }
  .controls { display: grid; grid-template-columns: 1fr 1.3fr 1.3fr; gap: 28px; align-items: start; }
  .control-label { font-weight: 600; font-size: 14px; margin-bottom: 8px; }
  .control-label.second { margin-top: 14px; }
  .control-help { color: #52606d; font-size: 12px; margin-top: 6px; }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 12px 0; }
  .stat-card { background: #fff; border: 1px solid #e1e4e8; border-radius: 8px; padding: 10px 14px; }
  .stat-value { font-size: 22px; font-weight: 600; }
  .stat-caption { font-size: 12px; color: #52606d; }
  .note { font-size: 12px; color: #52606d; margin: 8px 0 0; }
  h2 { font-size: 16px; margin: 18px 0 8px; }
  @media (max-width: 900px) { .controls { grid-template-columns: 1fr; } .stats { grid-template-columns: 1fr 1fr; } }
</style>
</head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>'''

RADIO_STYLE = {'display': 'block', 'marginBottom': '4px', 'fontSize': '14px'}

app.layout = html.Div(className='page', children=[
    html.H1('NC fatal crash hotspots, 2015 to 2024'),
    html.P(f'Density clustering (DBSCAN or HDBSCAN) of the {len(geo):,} fatal crashes that have coordinates '
           f'({len(geo) / len(crashes) * 100:.1f}% of {len(crashes):,}). '
           'Choose a crash set, period and method, and adjust the settings; everything below updates.',
           className='lede'),

    html.Div(className='panel controls', children=[
        html.Div([
            html.Div('Crashes to cluster', className='control-label'),
            dcc.RadioItems(
                id='crash-set', value=DEFAULT_SET,
                options=[{'label': f' {label} ({len(geo) if col is None else int(geo[col].sum()):,})',
                          'value': key} for key, (label, col, _, _, _) in CRASH_SETS.items()],
                labelStyle=RADIO_STYLE),
            html.Div('Years', className='control-label second'),
            dcc.Dropdown(id='period', value=DEFAULT_PERIOD, clearable=False, searchable=False,
                         options=[{'label': label, 'value': key} for key, (label, _, _) in PERIODS.items()],
                         style={'fontSize': '14px'}),
            html.Div('All years, either half of the decade, or a single year.', className='control-help'),
        ]),
        html.Div([
            html.Div('Method', className='control-label'),
            dcc.RadioItems(id='method', value=DEFAULT_METHOD,
                           options=[{'label': f' {label}', 'value': key} for key, label in METHODS.items()],
                           labelStyle=RADIO_STYLE),
            html.Div(id='eps-label', className='control-label second'),
            dcc.Slider(id='eps-mi', min=0.1, max=1.5, step=0.05, value=DEFAULT_EPS_MI,
                       marks={v: f'{v:g}' for v in [0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5]}),
            html.Div('How close two crashes must be to count as neighbours, in miles (1 mile = 1.61 km). '
                     'Above about 1 mile, DBSCAN chains whole cities into one cluster. HDBSCAN ignores this '
                     'setting for clustering.', className='control-help'),
        ]),
        html.Div([
            html.Div(id='min-label', className='control-label'),
            dcc.Slider(id='min-crashes', min=3, max=20, step=1, value=CRASH_SETS[DEFAULT_SET][4],
                       marks={v: str(v) for v in [3, 5, 10, 15, 20]}),
            html.Div('DBSCAN: crashes needed within the distance, counting the crash itself, to seed a hotspot. '
                     'HDBSCAN: the smallest group of crashes that counts as a hotspot. Smaller crash sets start '
                     'at 3.', className='control-help'),
            dcc.Checklist(id='weighted', value=[], style={'marginTop': '12px', 'fontSize': '14px'},
                          options=[{'label': ' Weight crashes by deaths (DBSCAN only)', 'value': 'yes'}]),
        ]),
    ]),

    html.Div(id='stats', className='stats'),

    html.Div(className='panel', style={'padding': '0', 'overflow': 'hidden'}, children=[
        dcc.Loading(type='circle', children=dcc.Graph(
            id='map', style={'height': '640px'}, config={'scrollZoom': True, 'displaylogo': False})),
    ]),
    html.P('Only North Carolina is drawn. Grey dots are crashes outside any hotspot. Coloured dots are crashes '
           'in a hotspot, one colour per hotspot. Translucent circles mark hotspot centres. Hover for details, '
           'scroll to zoom, and click a legend entry to hide a layer. Your zoom is kept when the settings '
           'change.', className='note'),

    html.H2('Choosing the distance: k-distance plot'),
    html.Div(className='panel', children=[
        dcc.Graph(id='kdist', config={'displaylogo': False}),
        html.P('Each crash\'s distance to its k-th nearest crash (k = minimum crashes), sorted. Where the curve '
               'bends upward is a reasonable DBSCAN distance: below it crashes sit in dense groups, above it '
               'they are scattered. The dashed line is the current distance setting.', className='note'),
    ]),

    html.H2('Hotspots, largest first'),
    html.Div(className='panel', children=[
        dash_table.DataTable(
            id='table', columns=[{'name': name, 'id': col} for col, name in TABLE_COLUMNS],
            sort_action='native', page_size=12,
            style_table={'overflowX': 'auto'},
            style_cell={'fontFamily': 'inherit', 'fontSize': '13px', 'padding': '6px 10px', 'textAlign': 'right'},
            style_cell_conditional=[{'if': {'column_id': c}, 'textAlign': 'left'}
                                    for c in ('hotspot', 'county', 'main_road', 'trend')],
            style_data_conditional=[
                {'if': {'filter_query': f'{{{c}}} >= {HIGHLIGHT_RATIO}', 'column_id': c}, **HIGHLIGHT}
                for c in ('drinking_ratio', 'speeding_ratio')],
            style_header={'fontWeight': '600', 'backgroundColor': '#f4f5f7', 'whiteSpace': 'normal'}),
        html.P(id='table-note', className='note'),
    ]),
])


@app.callback(Output('min-crashes', 'value'), Input('crash-set', 'value'))
def default_minimum(set_key):
    """Each crash set starts at its own minimum; smaller sets need a smaller one to form hotspots."""
    return CRASH_SETS[set_key][4]


@app.callback(Output('weighted', 'options'), Input('method', 'value'))
def method_controls(method):
    """HDBSCAN has no sample weights, so the deaths option is greyed out for it."""
    return [{'label': ' Weight crashes by deaths (DBSCAN only)', 'value': 'yes', 'disabled': method == 'hdbscan'}]


@app.callback(
    Output('map', 'figure'), Output('stats', 'children'), Output('table', 'data'), Output('kdist', 'figure'),
    Output('eps-label', 'children'), Output('min-label', 'children'), Output('table-note', 'children'),
    Input('crash-set', 'value'), Input('period', 'value'), Input('method', 'value'), Input('eps-mi', 'value'),
    Input('min-crashes', 'value'), Input('weighted', 'value'))
def update(set_key, period, method, eps_mi, min_crashes, weighted):
    eps_mi, min_crashes = float(eps_mi), int(min_crashes)
    weighted = bool(weighted) and method == 'dbscan'
    pts, summary, statewide = find_hotspots(set_key, period, method, eps_mi, min_crashes, weighted)
    label = CRASH_SETS[set_key][0]
    period_label = PERIODS[period][0]

    in_hotspot = int((pts.hotspot_no > 0).sum())
    deaths_in = int(summary.deaths.sum())
    deaths_all = int(pts.FATALS.sum())
    what = 'fatal crashes' if set_key == 'all' else f'{label.lower()} crashes'
    stats = [
        stat_card(f'{len(summary):,}', f'hotspots ({METHODS[method].split(" ")[0]}, {period_label})'),
        stat_card(f'{in_hotspot:,} of {len(pts):,} ({in_hotspot / max(len(pts), 1) * 100:.1f}%)',
                  f'{what} in a hotspot'),
        stat_card(f'{deaths_in:,} of {deaths_all:,}', 'deaths in a hotspot'),
        stat_card(f'{summary.span_mi.max():g} mi' if len(summary) else 'none', 'widest hotspot'),
    ]

    if set_key == 'all':
        note = ('"All fatal crashes here" equals the hotspot\'s own crashes. ')
    else:
        note = (f'"All fatal crashes here" counts fatal crashes of any kind within {eps_mi:g} mi of a hotspot '
                'crash, in the same period. ')
    note += (f'Statewide in {period_label}: {statewide["drinking"]:.1f}% of fatal crashes involve a drinking '
             f'driver and {statewide["speeding"]:.1f}% involve speeding. The "x statewide" columns divide a '
             f'hotspot\'s share by these; {HIGHLIGHT_RATIO:g}x or more is highlighted. Busy roads have more '
             'crashes of every kind, so these shares are not driven by traffic volume the way raw counts are.')
    if period == 'all':
        note += (' Trend: "emerging" if at least 75% of a hotspot\'s crashes are from 2020-24, "fading" if at '
                 'most 25% are, otherwise "persistent".')
    note += ' Main road groups spellings of the same route (I-40, I-40 E, I-40 RAMP).'

    eps_label = (f'Distance between crashes: {eps_mi:g} mile{"" if eps_mi == 1 else "s"} '
                 f'({eps_mi * KM_PER_MI:.2g} km)')
    if method == 'hdbscan':
        eps_label += ' - not used by HDBSCAN'
    min_label = (f'Minimum crashes per hotspot: {min_crashes}' if method == 'dbscan'
                 else f'Minimum hotspot size: {min_crashes} crashes')
    if weighted:
        min_label = f'Minimum deaths per hotspot seed: {min_crashes}'

    return (build_map(set_key, pts, summary), stats,
            summary.drop(columns=['lat', 'lon']).to_dict('records'),
            build_kdist(set_key, period, min_crashes, eps_mi, method),
            eps_label, min_label, note)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8050, help='port to serve on (default 8050)')
    app.run(host='127.0.0.1', port=parser.parse_args().port, debug=False)
