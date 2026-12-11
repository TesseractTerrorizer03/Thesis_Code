"""Build standalone cluster viewers from the downloaded test probabilities."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import dataset
from models import project


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / 'results/full/report'
LABELS = {
    'gmm': 'GMM', 'vmf_unlinked': 'Gaussian–vMF · unlinked',
    'vmf_linked': 'Gaussian–vMF · linked', 'kent_unlinked': 'Gaussian–Kent · unlinked',
    'kent_linked': 'Gaussian–Kent · linked',
}
COLORS = ['#245fbc', '#c44729', '#00836c', '#8a49a3', '#926600',
          '#c54483', '#3c777e', '#554bc3', '#658330', '#9a593c']


def load_clusters(report=REPORT, *, gmm_k=None):
    parts = dataset.split_panel(dataset.load())
    panel = parts['test']
    settings = json.loads((report / 'transforms.json').read_text())
    locations = {}
    for variant, transform in settings.items():
        gaps = (panel[list(dataset.ECONOMIC)].to_numpy() - transform['anchors']) / transform['economic_scale']
        points, _ = project(gaps, transform['projection_radius'])
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=1e-12)
        locations[variant] = points
    winners = pd.read_csv(report / 'validation_winners.csv', float_precision='round_trip')
    probabilities = pd.read_csv(report / 'regime_probabilities.csv', parse_dates=['date'])
    assignments = {}
    for fit_id, group in probabilities.groupby('fit_id'):
        rows = group.set_index('date').sort_index()
        pd.testing.assert_index_equal(rows.index, panel.index)
        k = int(winners.loc[winners.fit_id.eq(fit_id), 'k'].iloc[0])
        p = rows[[f'regime_{i}' for i in range(1, k + 1)]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-10)
        if not np.isfinite(p).all() or np.any(p < 0):
            raise ValueError(f'Invalid probabilities for {fit_id}')
        assignments[fit_id] = p
    if set(winners.fit_id) != set(assignments):
        raise ValueError('Validation winners and exported probabilities disagree')

    if gmm_k is not None and not winners.loc[winners.model.eq('gmm'), 'k'].eq(gmm_k).all():
        performance = pd.read_csv(report / 'performance.csv', float_precision='round_trip')
        gmm = (
            performance.loc[performance.model.eq('gmm') & performance.k.eq(gmm_k)]
            .sort_values(['validation_joint', 'parameters', 'spec', 'start'],
                         ascending=[False, True, True, True])
            .drop_duplicates(['budget', 'variant'])
        )
        old_gmm = winners.loc[winners.model.eq('gmm')]
        groups = ['budget', 'variant']
        if set(map(tuple, gmm[groups].to_numpy())) != set(map(tuple, old_gmm[groups].to_numpy())):
            raise ValueError(f'Missing an eligible GMM with K={gmm_k} for a start budget and variant.')
        gmm = gmm.loc[:, winners.columns]
        needed = gmm.loc[~gmm.fit_id.isin(assignments)].drop_duplicates('fit_id')
        if not needed.empty:
            recovered = load_retained_fits(report, parts, needed)
            assignments.update({fit_id: posterior for fit_id, (_, posterior) in recovered.items()})
        winners = pd.concat([winners.loc[winners.model.ne('gmm')], gmm], ignore_index=True)
        assignments = {fit_id: assignments[fit_id] for fit_id in winners.fit_id.unique()}
    return panel, winners, locations, assignments


def load_retained_fits(report, parts, fits):
    """Load fitted parameters and test responsibilities checked against the archive."""
    from models import Spec, Transform, initializations, score
    from run import fit_start, numerical_threads, read_start

    frozen = json.loads((report / 'frozen_selection.json').read_text())
    hashes = {r['checkpoint']: r['checkpoint_sha256'] for r in frozen['models']}
    archived = {}
    for metric in ('joint', 'conditional'):
        archived[metric] = pd.read_csv(
            report / f'daily_test_{metric}.csv', usecols=['date', *fits.fit_id],
            index_col='date', parse_dates=True, float_precision='round_trip',
        )
        pd.testing.assert_index_equal(archived[metric].index, parts['test'].index)

    result = {}
    training_values = parts['train'].to_numpy()
    test_values = parts['test'].to_numpy()
    with numerical_threads():
        for (variant, k), rows in fits.groupby(['variant', 'k']):
            transform = Transform.from_training(training_values, variant)
            train, validation = (
                transform.apply(parts[split].to_numpy()) for split in ('train', 'validation')
            )
            starts = None
            for row in rows.itertuples(index=False):
                spec = Spec(row.family, k, row.linked, row.covariance, row.floor)
                checkpoint = report.parent / row.checkpoint
                expected_hash = hashes[row.checkpoint]
                if expected_hash != row.checkpoint_sha256:
                    raise ValueError(f'Inconsistent frozen selection for {row.fit_id}')
                if checkpoint.is_file():
                    if dataset.sha256(checkpoint) != expected_hash:
                        raise ValueError(f'Checkpoint checksum mismatch for {row.fit_id}')
                    record = read_start(checkpoint, frozen, spec, row.start)
                else:
                    if starts is None:
                        starts = initializations(train.flat, k, int(rows.start.max()) + 1)
                    # Reproduce the retained seed using the full run's iteration limit.
                    record = fit_start(frozen['fingerprint'], spec, row.start, train, validation,
                                       transform, starts[row.start], max_iter=500)
                if record['fit'] is None:
                    raise ValueError(f'Could not reproduce {row.fit_id}. Use the original checkpoint.')
                data = record['transform'].apply(test_values)
                joint, conditional, posterior = score(record['fit'], data, record['transform'])
                np.testing.assert_allclose(
                    [record['training'], record['validation']],
                    [row.training_joint, row.validation_joint], rtol=0, atol=1e-8,
                    err_msg=f'Training or validation score mismatch for {row.fit_id}',
                )
                for metric, values_by_day in [('joint', joint), ('conditional', conditional)]:
                    np.testing.assert_allclose(
                        values_by_day, archived[metric][row.fit_id], rtol=0, atol=1e-8,
                        err_msg=f'Daily {metric} score mismatch for {row.fit_id}',
                    )
                np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-10)
                result[row.fit_id] = record, posterior
    return result


def sphere_moments(fit, component):
    """Mean and covariance of one fitted directional component on S²."""
    from kent import normalizer

    if fit['spec'].family == 'vmf':
        direction = fit['direction'][component]
        moments = normalizer(fit['kappa'], np.zeros(2))
        tangent = moments.dlambda[0]
        axial = 1 - 2 * tangent - moments.dkappa ** 2
        covariance = tangent * np.eye(3) + (axial - tangent) * np.outer(direction, direction)
    else:
        frame = fit['frame'][component]
        direction = frame[:, 0]
        moments = normalizer(fit['kappa'], fit['lambda'][component])
        # Tangent sign symmetries give zero cross moments in the Kent frame.
        axial = 1 - moments.dlambda.sum() - moments.dkappa ** 2
        covariance = (frame * np.r_[axial, moments.dlambda]) @ frame.T
    return moments.dkappa * direction, covariance


def fitted_return_moments(record):
    """Daily component means and standard deviations in the original return units."""
    from models import MARKET_DIM

    fit = record['fit']
    scale = record['transform'].market_scale
    mean = fit['coefficients'][:, 0, :MARKET_DIM].copy()
    variance = np.diagonal(fit['covariances'], axis1=1, axis2=2)[:, :MARKET_DIM].copy()
    if fit['spec'].linked:
        for component in range(fit['spec'].k):
            sphere_mean, sphere_covariance = sphere_moments(fit, component)
            slopes = fit['coefficients'][component, 1:]
            mean[component] += sphere_mean @ slopes
            variance[component] += np.einsum('ij,ik,kj->j', slopes, sphere_covariance, slopes)
    return mean * scale, np.sqrt(variance) * scale


def compare_variants(winners, assignments):
    """Match adjusted regime numbers to the raw fit by test-date overlap."""
    comparisons = []
    for (budget, model), rows in winners.groupby(['budget', 'model']):
        fits = rows.set_index('variant')['fit_id']
        raw = assignments[fits['raw']]
        adjusted = assignments[fits['vol_adjusted']]
        raw_labels, adjusted_labels = raw.argmax(axis=1), adjusted.argmax(axis=1)
        overlap = np.zeros((raw.shape[1], adjusted.shape[1]), dtype=int)
        np.add.at(overlap, (raw_labels, adjusted_labels), 1)
        raw_ids, adjusted_ids = linear_sum_assignment(overlap, maximize=True)
        mapping = dict(zip(adjusted_ids.tolist(), raw_ids.tolist()))
        for regime in range(adjusted.shape[1]):
            if regime not in mapping:
                mapping[regime] = raw.shape[1] + len(mapping) - len(adjusted_ids)
        aligned = np.array([mapping[regime] for regime in adjusted_labels])
        comparisons.append(dict(
            budget=budget, model=model, raw_fit=fits['raw'], adjusted_fit=fits['vol_adjusted'],
            raw_labels=raw_labels.tolist(), adjusted_labels=aligned.tolist(),
            adjusted_mapping=[mapping[regime] for regime in range(adjusted.shape[1])],
            changed=int(np.count_nonzero(raw_labels != aligned)),
            mean_confidence_change=float(np.abs(raw.max(axis=1) - adjusted.max(axis=1)).mean()),
        ))
    return comparisons


def locations_by_reading(panel):
    """Group test rows by the exact CFNAI and Core PCE values."""
    readings = panel[list(dataset.ECONOMIC)].to_numpy()
    _, inverse = np.unique(readings, axis=0, return_inverse=True)
    groups = {}
    for i, key in enumerate(inverse):
        groups.setdefault(int(key), []).append(i)
    return list(groups.values())


def export_viewers(panel, winners, locations, assignments, output=ROOT):
    payload = dict(
        dates=panel.index.strftime('%Y-%m-%d').tolist(),
        readings=panel[list(dataset.ECONOMIC)].to_numpy().round(6).tolist(),
        points={variant: values.round(8).tolist() for variant, values in locations.items()},
        confidence={fit: p.max(axis=1).round(8).tolist() for fit, p in assignments.items()},
        locations=locations_by_reading(panel),
        comparisons=compare_variants(winners, assignments),
        selections=winners[['budget', 'variant', 'model', 'fit_id', 'k']].to_dict('records'),
        colors=COLORS, labels=LABELS)
    files = []
    for view, title, filename in (
        ('sphere', 'Bloomberg cluster assignments on the sphere', 'Visualize_Clusters_3D.html'),
        ('timeline', 'Bloomberg cluster assignments over time', 'Visualize_Clusters_Assignments.html'),
    ):
        html = PAGE.replace('@TITLE@', title).replace('@VIEW@', view)
        html = html.replace('@DATA@', json.dumps(payload, separators=(',', ':')).replace('<', '\\u003c'))
        path = output / filename
        path.write_text(html, encoding='utf-8')
        files.append(path)
    return files


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>@TITLE@</title>
<style>
*{box-sizing:border-box} body{font:15px system-ui;color:#16263c;background:#edf2f8;margin:0}
main{max-width:1120px;margin:auto;padding:28px 18px} h1{font-size:clamp(24px,4vw,36px);margin:0 0 8px}
p{line-height:1.5;margin:8px 0 16px} .controls{display:flex;gap:14px;align-items:end;flex-wrap:wrap}
label{display:grid;gap:4px;font-size:13px;font-weight:650} select,button{font:inherit;padding:7px;border:1px solid #a8b8cc;border-radius:5px;background:white;color:inherit}
figure{position:relative;margin:18px 0 8px;background:white;border:1px solid #a8b8cc;border-radius:12px;overflow:hidden}
canvas{width:100%;display:block;touch-action:none} #tip{min-height:3em;padding:12px;border-top:1px solid #d8e3ef;font-variant-numeric:tabular-nums}
#legend{display:flex;gap:15px;flex-wrap:wrap;margin:12px 0} .key::before{content:"";display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:50%;background:var(--color)}
small{color:#455b75}
#comparison-summary{font-variant-numeric:tabular-nums}
#day-details{padding:12px;border-top:1px solid #d8e3ef}
#day-details summary{cursor:pointer;font-weight:650}
#day-table{overflow:auto;max-height:18rem;margin-top:8px}
table{border-collapse:collapse;width:100%;font-size:13px;text-align:left}
td,th{padding:4px 8px;border-bottom:1px solid #dde5ee;white-space:nowrap}
</style></head><body data-view="@VIEW@"><main>
<h1>@TITLE@</h1><p id="intro"></p>
<div class="controls">
<label>Return variant<select id="variant"><option value="vol_adjusted">Volatility-adjusted</option><option value="raw">Raw</option><option value="changes">Raw vs adjusted · changes</option></select></label>
<label>Starting points<select id="budget"><option value="first_four">First four shared starts</option><option value="prior">Historical budgets</option></select></label>
<label>Model<select id="model"></select></label>
<label id="points-control">Sphere marks<select id="marks"><option value="exact">Exact locations</option><option value="daily">One mark per trading date</option></select></label>
<button id="reset" type="button">Reset rotation</button>
</div>
<p id="comparison-summary" aria-live="polite"></p>
<div id="legend"></div>
<figure aria-label="@TITLE@">
<canvas id="plot" tabindex="0"></canvas><div id="tip" aria-live="polite"></div>
<details id="day-details" hidden><summary id="day-heading"></summary><div id="day-table"></div></details>
</figure>
<small>Raw and adjusted regime labels are matched by maximum overlap on the common test dates. Colors can refer to different regimes when you switch models or start budgets.</small>
</main>
<script type="application/json" id="data">@DATA@</script>
<script>
'use strict';
const D = JSON.parse(document.querySelector('#data').textContent);
const get = id => document.getElementById(id);
const [canvas, model, variant, budget, marks, tip, legend] =
  ['plot','model','variant','budget','marks','tip','legend'].map(get);
const ctx = canvas.getContext('2d');
const isSphere = document.body.dataset.view === 'sphere';
const differenceColors = ['#97a6bb', '#bc361c'];
const sameGeometry = JSON.stringify(D.points.raw) === JSON.stringify(D.points.vol_adjusted);
let yaw = -0.35, pitch = 0.32, drag = null, hover = -1, targets = [];
let chosen, comparison, confidence, groups, changes, plotPoints;
get('intro').textContent = isSphere
  ? 'Drag or use the arrow keys to rotate. The exact view sizes each marker by the number of trading dates with those readings. Click a marker to see its dates.'
  : 'Follow regime assignments and confidence through time alongside the underlying CFNAI and Core PCE readings. Hover or use the arrow keys to inspect a date.';
get('reset').hidden = !isSphere;
get('points-control').hidden = !isSphere;
for (const [key, title] of Object.entries(D.labels)) model.add(new Option(title, key));

function differenceMode() {
  return variant.value === 'changes';
}
function selectFit() {
  const geometry = variant.value === 'raw' ? 'raw' : 'vol_adjusted';
  chosen = D.selections.find(r => r.variant === geometry && r.budget === budget.value && r.model === model.value);
  comparison = D.comparisons.find(r => r.budget === budget.value && r.model === model.value);
  confidence = D.confidence[chosen.fit_id];
  changes = comparison.raw_labels.map((label,i) => Number(label !== comparison.adjusted_labels[i]));
  groups = geometry === 'raw' ? comparison.raw_labels : comparison.adjusted_labels;
  plotPoints = D.points[geometry];
  const moved = comparison.changed;
  const countText = isSphere
    ? D.dates.length.toLocaleString()+' test dates at '+D.locations.length+' distinct CFNAI and Core PCE locations. '
    : D.dates.length.toLocaleString()+' test dates. ';
  const geometryText = isSphere
    ? (sameGeometry ? 'Both return variants have identical sphere coordinates. ' :
      (differenceMode() ? 'Changes are shown on the adjusted fit’s sphere coordinates. ' : ''))
    : '';
  get('comparison-summary').textContent = countText + geometryText
    + moved+' dates ('+(100*moved/D.dates.length).toFixed(1)+'%) change their most likely regime after matching labels.';
  legend.replaceChildren();
  const colors = differenceMode() ? differenceColors : D.colors;
  const labels = differenceMode() ? ['Same regime', 'Changed regime'] :
    [...new Set(groups)].sort((a,b)=>a-b).map(i=>'Regime '+(i+1));
  const colorIds = differenceMode() ? [0,1] : [...new Set(groups)].sort((a,b)=>a-b);
  labels.forEach((name, i) => {
    const label = document.createElement('span');
    label.className = 'key';
    label.style.setProperty('--color', colors[colorIds[i]]);
    label.textContent = name;
    legend.append(label);
  });
  hover = -1;
  get('day-details').hidden = true;
  render();
}

function showDays(days) {
  if (!days || !days.length) return;
  const details = get('day-details');
  get('day-heading').textContent = days.length+' trading date'+(days.length===1?'':'s')
    +' · '+D.dates[days[0]]+(days.length>1?' to '+D.dates[days.at(-1)]:'');
  const table = document.createElement('table');
  const headings = ['Date', 'Raw regime', 'Raw probability', 'Adjusted regime', 'Adjusted probability'];
  function appendRow(values, tag) {
    const row = document.createElement('tr');
    for (const value of values) {
      const cell = document.createElement(tag);
      cell.textContent = value;
      row.append(cell);
    }
    table.append(row);
  }
  appendRow(headings, 'th');
  for (const i of days) {
    appendRow([D.dates[i], comparison.raw_labels[i]+1,
      percent(D.confidence[comparison.raw_fit][i]), comparison.adjusted_labels[i]+1,
      percent(D.confidence[comparison.adjusted_fit][i])], 'td');
  }
  get('day-table').replaceChildren(table);
  details.hidden = false;
  details.open = true;
}
function percent(value) {
  return (100*value).toFixed(1)+'%';
}
function line(points, color, width=1) {
  ctx.beginPath();
  points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  ctx.strokeStyle=color; ctx.lineWidth=width; ctx.stroke();
}
function dot(x,y,r,color) {
  ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fillStyle=color; ctx.fill();
}
function sphere(w,h) {
  const cx=w/2, cy=h/2, r=Math.min(w,h)*0.41;
  const rotate = ([x,y,z]) => {
    const x1 = x*Math.cos(yaw)+z*Math.sin(yaw), z1=z*Math.cos(yaw)-x*Math.sin(yaw);
    const y2 = y*Math.cos(pitch)-z1*Math.sin(pitch), depth=y*Math.sin(pitch)+z1*Math.cos(pitch);
    return [cx+r*x1,cy-r*y2,depth];
  };
  dot(cx,cy,r,'#f3f7fc');
  for (let a=0; a<12; a++) {
    const paths = [[],[]];
    for (let j=0;j<=96;j++) {
      const t=j*Math.PI/48, l=a*Math.PI/6, b=(a+1)*Math.PI/13;
      paths[0].push(rotate([Math.cos(l)*Math.sin(t),Math.sin(l)*Math.sin(t),Math.cos(t)]));
      paths[1].push(rotate([Math.sin(b)*Math.cos(t),Math.sin(b)*Math.sin(t),Math.cos(b)]));
    }
    for (const path of paths) line(path,'#dfe8f2');
  }
  ctx.beginPath(); ctx.arc(cx,cy,r,0,2*Math.PI); ctx.strokeStyle='#a7b9ce'; ctx.stroke();
  const neutral=rotate([0,0,1]);
  dot(neutral[0],neutral[1],5,'#142536');
  ctx.fillStyle='#142536'; ctx.fillText('CFNAI 0 · Core PCE 2%',neutral[0]+8,neutral[1]-8);
  const daily = marks.value === 'daily';
  const categories = differenceMode() ? changes : groups;
  const colors = differenceMode() ? differenceColors : D.colors;
  targets = [];
  for (const days of D.locations) {
    const point = plotPoints[days[0]];
    if (daily) {
      days.forEach((i, index) => {
        targets.push([...rotate(spread(point, index, days.length)), i, [i], 2.2]);
      });
    } else {
      targets.push([...rotate(point), days[0], days, 2.7+1.25*Math.sqrt(days.length)]);
    }
  }
  targets.sort((a,b)=>a[2]-b[2]);
  for (const [x,y,z,i,days,radius] of targets) {
    ctx.globalAlpha = (z<0 ? 0.37 : 0.92);
    const counts = Array(colors.length).fill(0);
    for (const day of days) counts[categories[day]]++;
    let angle = -Math.PI/2;
    counts.forEach((count,j)=>{
      if (!count) return;
      const end = angle+2*Math.PI*count/days.length;
      ctx.beginPath();
      ctx.moveTo(x,y);
      ctx.arc(x,y,radius,angle,end);
      ctx.closePath();
      ctx.fillStyle=colors[j];
      ctx.fill();
      angle=end;
    });
    if (!daily || i===hover) {
      ctx.beginPath(); ctx.arc(x,y,radius,0,2*Math.PI);
      ctx.strokeStyle=i===hover?'#16263c':'#fff'; ctx.lineWidth=i===hover?2:0.8; ctx.stroke();
    }
  }
  ctx.globalAlpha=1;
}
// Small, deterministic offsets confined to the sphere and used only in daily display mode.
function spread(point, index, count) {
  if (count === 1) return point;
  const norm = Math.hypot(...point);
  const [x,y,z] = point.map(v=>v/norm);
  const u = Math.abs(z)<0.85 ? [-y,x,0] : [0,-z,y];
  const tangentNorm = Math.hypot(...u);
  const a = u.map(v=>v/tangentNorm);
  const b = [y*a[2]-z*a[1],z*a[0]-x*a[2],x*a[1]-y*a[0]];
  const radius = 0.018*Math.sqrt(index), angle = index*Math.PI*(3-Math.sqrt(5));
  return [x,y,z].map((v,i) => v*Math.cos(radius)
    +(a[i]*Math.cos(angle)+b[i]*Math.sin(angle))*Math.sin(radius));
}
function timeline(w,h) {
  const left=56, right=w-18, n=D.dates.length;
  const x=i=>left+(right-left)*i/(n-1);
  targets=D.dates.map((_,i)=>[x(i),0,0,i,[i],2]);
  function panel(top,bottom,values,title,color,reference) {
    const min=Math.min(...values, ...(reference===undefined?[]:[reference]));
    const max=Math.max(...values, ...(reference===undefined?[]:[reference]));
    const y=v=>bottom-(bottom-top)*(v-min)/(max-min || 1);
    ctx.fillStyle='#16263c'; ctx.fillText(title,left,top-9);
    ctx.fillText(max.toFixed(1),9,top+4); ctx.fillText(min.toFixed(1),9,bottom);
    line([[left,top],[left,bottom],[right,bottom]],'#bac9da');
    if(reference!==undefined) line([[left,y(reference)],[right,y(reference)]],'#ccd8e6');
    line(values.map((v,i)=>[x(i),y(v)]),color,1.5);
  }
  ctx.fillStyle='#16263c'; ctx.fillText(differenceMode()?'Changes between raw and adjusted fits':'Most likely regime',left,24);
  for(let i=0;i<n;i++) {
    ctx.fillStyle=differenceMode()?differenceColors[changes[i]]:D.colors[groups[i]];
    ctx.fillRect(x(i),32,Math.max(1, (right-left)/(n-1)+0.2),24);
  }
  panel(92,174,confidence,differenceMode()?'Adjusted fit · most likely regime probability':'Probability of the most likely regime','#245fbc');
  panel(217,310,D.readings.map(r=>r[0]),'Economic Growth (CFNAI)','#00836c',0);
  panel(353,447,D.readings.map(r=>r[1]),'Core PCE 3-month annualized (%)','#955327',2);
  ctx.fillStyle='#16263c';
  ctx.fillText(D.dates[0],left,472);
  ctx.textAlign='right'; ctx.fillText(D.dates[n-1],right,472); ctx.textAlign='left';
  if(hover>=0) line([[x(hover),30],[x(hover),449]],'#17253a');
}
function render() {
  const w=canvas.clientWidth, h=isSphere?Math.max(360,Math.min(630,w*0.66)):490;
  const ratio=window.devicePixelRatio||1;
  canvas.style.height=h+'px'; canvas.width=w*ratio; canvas.height=h*ratio;
  ctx.scale(ratio,ratio); ctx.font='12px system-ui';
  if(isSphere) sphere(w,h); else timeline(w,h);
  const target = targets.find(t => t[3] === hover);
  if (!target) {
    tip.textContent=isSphere
      ? (marks.value==='daily'
          ? targets.length.toLocaleString()+' daily marks. Nearby dates are spread slightly on the sphere for display.'
          : targets.length+' exact markers. Size shows the day count and slices show the share in each regime or change category.')
      : 'Move across the timeline to see both fitted assignments for a trading date.';
    return;
  }
  const days = target[4], [g,p] = D.readings[hover];
  const prefix = 'CFNAI '+g.toFixed(2)+' · Core PCE '+p.toFixed(2)+'% · ';
  if (days.length>1) {
    const changed = days.reduce((sum,i)=>sum+changes[i],0);
    tip.textContent=prefix+days.length+' trading dates · '+changed+' change regime between fits. Click for dates.';
  } else {
    tip.textContent=D.dates[hover]+' · '+prefix
      +'Raw regime '+(comparison.raw_labels[hover]+1)+' ('+percent(D.confidence[comparison.raw_fit][hover])+')'
      +' · Adjusted regime '+(comparison.adjusted_labels[hover]+1)+' ('+percent(D.confidence[comparison.adjusted_fit][hover])+')';
  }
}
function hit(e) {
  const box=canvas.getBoundingClientRect(), mx=e.clientX-box.left, my=e.clientY-box.top;
  let best=Infinity, selected=-1;
  for(const [x,y,,i,,radius] of targets){
    const d=(x-mx)**2+(isSphere?(y-my)**2:0);
    if ((!isSphere || d<=(radius+4)**2) && d<=best){best=d; selected=i;}
  }
  return selected;
}
canvas.addEventListener('pointerdown', e=>{
  if(isSphere){drag={x:e.clientX,y:e.clientY,rotated:false}; canvas.setPointerCapture(e.pointerId);}
});
canvas.addEventListener('pointerup', e=>{
  if (!drag || !drag.rotated) showDays(targets.find(t=>t[3]===hit(e))?.[4]);
  drag = null;
});
canvas.addEventListener('pointercancel', ()=>drag=null);
canvas.addEventListener('pointermove', e=>{
  if(drag){
    const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
    if (Math.abs(dx)+Math.abs(dy)<2) return;
    yaw+=dx*0.009; pitch+=dy*0.009;
    drag={x:e.clientX,y:e.clientY,rotated:true}; hover=-1; render(); return;
  }
  const selected=hit(e);
  if(selected!==hover){hover=selected;render();}
});
canvas.addEventListener('pointerleave',()=>{if(!drag){hover=-1;render();}});
canvas.addEventListener('keydown', e=>{
  if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return;
  e.preventDefault();
  const delta=['ArrowLeft','ArrowUp'].includes(e.key)?-1:1;
  if(isSphere){if(['ArrowLeft','ArrowRight'].includes(e.key)) yaw+=0.15*delta; else pitch+=0.15*delta;}
  else hover=Math.max(0,Math.min(D.dates.length-1,hover+delta));
  render();
});
get('reset').onclick=()=>{yaw=-0.35;pitch=0.32;render();};
[model,variant,budget,marks].forEach(el=>el.addEventListener('change',selectFit));
window.addEventListener('resize',render);
selectFit();
</script></body></html>
"""
