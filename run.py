"""Reproduce the Antalya coverage experiment: python run.py [--evcharge PATH]."""
import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix, eye, hstack
from scipy.spatial import cKDTree
import matplotlib
from evcover.geometry import EARTH, chord, coverage, xyz

ROOT=Path(__file__).resolve().parent
RADII=(3,5,8)
BUDGETS=(3,5,10)
REPS=500
SEED=20261205
PUBLIC={'herkese_acik'}

def csvout(path, rows):
    if not rows: raise ValueError(f'No rows for {path}')
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def station_data(db=None):
    if db is None:
        snapshot=json.loads((ROOT/'data/evcharge_antalya_snapshot.json').read_text(encoding='utf-8'))
        return snapshot['records'],snapshot['provenance']
    if db:
        import duckdb
        con=duckdb.connect(str(db),read_only=True)
        # Verify and accept only explicit public classifications.
        groups=con.execute("""select access_class,count(*) from stg_station
             where lower(trim(province))='antalya' group by access_class""").fetchall()
        public=[x for x,n in groups if x and x.strip().casefold() in
                PUBLIC]
        if not public: raise ValueError(f'No verified public classification: {groups}')
        rows=con.execute("""select cast(a.station_id as varchar),a.station_name,a.district,
          a.latitude,a.longitude,max(s.power_kw) as dc_kw from stg_station a join stg_socket s using(station_id)
          where lower(trim(a.province))='antalya' and a.access_class in
          (select unnest(?)) and lower(trim(s.current_type))='dc'
          group by all order by 1""",[public]).fetchall()
        version=con.execute('select source_version from incremental_state where singleton').fetchone()
        note={'station_source':'EVCharge / VeriApi.Pro','source_listing_count':sum(n for x,n in groups),
              'source_version':str(version[0]) if version else 'unknown',
              'access_counts':dict(groups),'strict_public_count':sum(n for x,n in groups if x in public)}
        con.close()
    keep={}
    for sid,name,district,lat,lon,power in rows:
        try: lat,lon,power=map(float,(lat,lon,power))
        except (ValueError,TypeError): continue
        if not (35.8<=lat<=37.6 and 29.1<=lon<=32.7 and 0<power<=2000): continue
        if sid not in keep or power>keep[sid]['power_kw']:
            keep[sid]=dict(station_id=sid,name=name or '',district=district or '',latitude=lat,longitude=lon,power_kw=power)
    return sorted(keep.values(),key=lambda r:r['station_id']),note

def points(rows):
    return xyz([(r['latitude'],r['longitude']) for r in rows])

def prep(rows, threshold=150, setback_km=.25):
    existing=[r for r in rows if r['power_kw']>=threshold]
    slower=[r for r in rows if r['power_kw']<threshold]
    distance=(cKDTree(points(existing)).query(points(slower))[0]
              if existing and slower else np.full(len(slower), np.inf))
    candidates=[]; seen=set()
    for r,d in zip(slower,distance):
        xy=(r['latitude'],r['longitude'])
        if (setback_km > 0 and d<=chord(setback_km)) or xy in seen: continue
        candidates.append(r); seen.add(xy)
    return existing,candidates

def union(A,selected):
    return np.asarray(A[:,selected].sum(axis=1)).ravel()>0

def greedy(A,w,k):
    picked=[]; live=w.copy()
    for _ in range(k):
        score=np.asarray(A.T@live).ravel()
        score[picked]=-np.inf
        j=int(np.argmax(score)); picked.append(j)
        live[A.indices[A.indptr[j]:A.indptr[j+1]]]=0
    return np.array(picked)

def solve_cardinality_milp(A,w,k, required_group=None):
    # Rows with no achievable coverage are structural zeros in the objective.
    active=np.asarray(A.getnnz(axis=1)>0).ravel()
    A=A[active,:]; w=w[active]
    n,m=A.shape
    matrix=hstack((-A,eye(n,format='csc')),format='csc')
    budget=hstack((csc_matrix(np.ones((1,m))),csc_matrix((1,n))),format='csc')
    constraints = [LinearConstraint(matrix,-np.inf,0), LinearConstraint(budget,k,k)]
    if required_group is not None:
        quota = csc_matrix(np.r_[required_group, np.zeros(n)].reshape(1, -1))
        constraints.append(LinearConstraint(quota, 1, np.inf))
    # z is continuous in [0,1]; for integral x and positive w, each z optimizes to 0 or 1.
    t=time.perf_counter()
    res=milp(np.r_[np.zeros(m),-w],integrality=np.r_[np.ones(m),np.zeros(n)],
      bounds=Bounds(np.zeros(m+n),np.ones(m+n)),
      constraints=constraints,
      options={'time_limit':35.0,'mip_rel_gap':1e-7})
    seconds=time.perf_counter()-t
    if res.x is None: raise RuntimeError(res.message)
    sel=np.flatnonzero(res.x[:m]>.5)
    if len(sel)!=k or not np.isclose(w@union(A,sel),-res.fun,atol=1e-3,rtol=1e-7):
        raise RuntimeError('MILP solution fails an independent direct coverage check')
    return sel,res,seconds

def run(args):
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'data/antalya_demand_2025.csv').open() as f: demand=list(csv.DictReader(f))
    coords=np.array([(float(r['latitude']),float(r['longitude'])) for r in demand])
    w=np.array([float(r['population_estimate']) for r in demand]); total=w.sum()
    da=xyz(coords)
    allstations,source=station_data(args.evcharge)
    if args.snapshot_output:
        args.snapshot_output.write_text(json.dumps({'provenance':source,'records':allstations},ensure_ascii=False,indent=2),encoding='utf-8')
    existing,cand=prep(allstations)
    csvout(out/'existing.csv',existing); csvout(out/'candidates.csv',cand)
    dist=cKDTree(points(existing)).query(da)[0]; candpoints=points(cand)
    summary=[]; random_rows=[]; chosen=[]; main=None
    for radius in RADII:
        base=dist<=chord(radius); base_pop=float(w[base].sum())
        rem=~base; A=coverage(da[rem],candpoints,radius); weights=w[rem]
        for k in BUDGETS:
            assert k<=len(cand)
            t=time.perf_counter(); g=greedy(A,weights,k); gtime=time.perf_counter()-t
            m,res,mtime=solve_cardinality_milp(A,weights,k)
            rg=np.random.default_rng(np.random.SeedSequence([SEED,radius,k]))
            values=[]
            for rep in range(REPS):
                ix=rg.choice(len(cand),k,replace=False)
                gain=float(weights@union(A,ix)); values.append(gain)
                random_rows.append(dict(radius_km=radius,budget=k,replicate=rep+1,increment=gain))
            a=float(weights@union(A,m)); b=float(weights@union(A,g))
            assert a+1e-4>=b if res.status==0 else True
            row=dict(radius_km=radius,budget=k,base_population=base_pop,base_pct=100*base_pop/total,
                 milp_increment=a,greedy_increment=b,random_mean=float(np.mean(values)),random_sd=float(np.std(values,ddof=1)),
                 random_p05=float(np.quantile(values,.05)),random_p95=float(np.quantile(values,.95)),
                 milp_pct=100*(base_pop+a)/total,greedy_pct=100*(base_pop+b)/total,
                 random_pct=100*(base_pop+np.mean(values))/total,milp_seconds=mtime,greedy_seconds=gtime,
                 solver_status=int(res.status),relative_gap=float(res.mip_gap))
            summary.append(row); print(radius,k,int(a),int(b),res.status,flush=True)
            for method,idx in [('MILP',m),('Greedy',g)]:
                for j in idx: chosen.append(dict(radius_km=radius,budget=k,method=method,**cand[j]))
            if (radius,k)==(5,5): 
                main=row
    csvout(out/'scenarios.csv',summary); csvout(out/'random_trials.csv',random_rows)
    csvout(out/'selected_sites.csv',chosen)
    def cpu_name():
        p=Path('/proc/cpuinfo')
        if p.is_file():
            return next((x.split(':',1)[1].strip() for x in p.read_text().splitlines() if x.startswith('model name')),platform.machine())
        return platform.processor() or platform.machine()
    meta=dict(**source,demand_cells=len(w),population=float(total),existing=len(existing),listed_dc=len(allstations),
              candidates=len(cand),seed=SEED,replicates=REPS,python=platform.python_version(),scipy=scipy.__version__,
              numpy=np.__version__,matplotlib=matplotlib.__version__,hardware=cpu_name())
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    (out/'headline.json').write_text(json.dumps(main,indent=2),encoding='utf-8')
    assert all(summary[i]['milp_increment']<=summary[i+1]['milp_increment']+1e-5
               for i in range(len(summary)-1) if summary[i]['radius_km']==summary[i+1]['radius_km'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--evcharge',type=Path,help='Optional EVCharge DuckDB with stg_station and stg_socket')
    p.add_argument('--snapshot-output',type=Path,help='Write the minimal reproducible station input')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    run(p.parse_args())
