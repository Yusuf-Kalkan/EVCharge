"""Regenerate paper data, tables, and the LaTeX PDF from experiment outputs."""
import csv,json,os,shutil,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent
P=R/'results'
m=json.loads((P/'metadata.json').read_text())
h=json.loads((P/'headline.json').read_text())
with (P/'scenarios.csv').open() as f: rows=list(csv.DictReader(f))

def latex(s):
    trans={'&':r'\&','%':r'\%','#':r'\#','$':r'\$','_':r'\_',
     'Ş':r'\c{S}','ş':r'\c{s}','İ':r'\.{I}','ı':r'\i{}','ğ':r'\u{g}','Ğ':r'\u{G}','ü':r'\"{u}','Ü':r'\"{U}',
     'ç':r'\c{c}','Ç':r'\c{C}','ö':r'\"{o}','Ö':r'\"{O}'}
    return ''.join(trans.get(c,c) for c in str(s))

def fmt(k): return f'{float(h[k]):,.0f}'
data={'NPoints':f"{m['demand_cells']:,}",'PopTotal':f"{m['population']:,.0f}",'ListingCount':m['source_listing_count'],
      'SiteCount':m['existing'],'DcCount':m['listed_dc'],'CandidateCount':m['candidates'],
      'BasePct':f"{h['base_pct']:.2f}",'MilpPct':f"{h['milp_pct']:.2f}",'RandomPct':f"{h['random_pct']:.2f}",
      'Gain':fmt('milp_increment'),'RandomMean':fmt('random_mean'),'RandomSD':fmt('random_sd'),
      'RandomLow':fmt('random_p05'),'RandomHigh':fmt('random_p95'),
      'TimeG':f"{h['greedy_seconds']*1000:.2f}",'TimeM':f"{h['milp_seconds']*1000:.2f}",
      'Cpu':m['hardware'],'PyVersion':m['python'],'ScipyVersion':m['scipy'],
      'EqualCount':sum(abs(float(x['milp_increment'])-float(x['greedy_increment']))<.001 for x in rows),
      'OptimalCount':sum(int(x['solver_status'])==0 for x in rows),
      'PctPointGain':f"{h['milp_pct']-h['base_pct']:.2f}"}
data.update(SourceDate=m.get('source_version','unknown').split('T')[0],
            PublicCount=m['strict_public_count'],
            SourceDescription='The EVCharge DuckDB staging tables supply the entire Antalya station inventory. We use only sites explicitly labeled herkese acik (open to everyone); private and membership-only listings are not part of the experiment. Site power is the maximum reported power among DC sockets, not station-level or AC power. We release a minimal Antalya extract rather than the complete project database.',
            PowerCaution='Maximum DC socket ratings and public access classifications are provider-reported and not field-verified.')
with (R/'paper_values.tex').open('w',encoding='utf-8') as f:
    for k,v in data.items(): f.write('\\newcommand{\\'+k+'}{'+latex(v)+'}\n')
with (R/'paper_scenarios.tex').open('w') as f:
    for a in rows:
        keys=['base_pct','milp_increment','greedy_increment','random_mean','milp_pct']
        vals=[f"{float(a[key]):.2f}" if key.endswith('pct') else f"{float(a[key])/1000:.1f}" for key in keys]
        f.write(' & '.join([a['radius_km'],a['budget'],*vals])+r' \\'+'\n')
    f.write(r'\bottomrule'+'\n')
engine=os.environ.get('TEX_ENGINE') or ('tectonic' if shutil.which('tectonic') else 'pdflatex')
if engine=='tectonic':
    subprocess.run(['tectonic', '--only-cached', 'paper.tex'], check=True, cwd=R)
else:
    for _ in range(2):
        subprocess.run([engine,'-interaction=nonstopmode','-halt-on-error','paper.tex'],check=True,cwd=R)
