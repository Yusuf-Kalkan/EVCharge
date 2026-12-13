"""Audit candidate eligibility from a compact EVCharge export or raw DuckDB."""
import argparse
import json
from pathlib import Path

import numpy as np

from depth import ROOT, compress, data, solve_budget_branch_bound, gain, heuristic, write_csv


def extract(db_path):
    import duckdb
    with duckdb.connect(str(db_path), read_only=True) as connection:
        version = connection.execute(
            "select source_version from incremental_state where singleton"
        ).fetchone()[0]
        rows = connection.execute("""
            select cast(a.station_id as varchar), a.latitude, a.longitude, a.access_class,
                   max(case when lower(trim(s.current_type))='dc'
                            and s.power_kw>0 and s.power_kw<=2000 then s.power_kw end) as dc,
                   count(*) filter (where lower(trim(s.current_type))='ac')>0 as has_ac
            from stg_station a left join stg_socket s using (station_id)
            where lower(trim(a.province))='antalya'
              and a.access_class in ('herkese_acik','uyelikli')
              and a.latitude between 35.8 and 37.6 and a.longitude between 29.1 and 32.7
            group by all order by 1
        """).fetchall()
    fields = ("station_id","latitude","longitude","access","power_kw","has_ac")
    return dict(source_version=version, records=[dict(zip(fields,row)) for row in rows])


def run(inventory, out):
    analysis = []
    main = None
    for label, permitted, include_ac, threshold in (
        ("public_dc_150", {"herkese_acik"}, False, 150),
        ("public_dc_100", {"herkese_acik"}, False, 100),
        ("public_dc_200", {"herkese_acik"}, False, 200),
        ("public_and_members_dc_150", {"herkese_acik","uyelikli"}, False, 150),
        ("public_ac_or_dc_150", {"herkese_acik"}, True, 150),
    ):
        stations = [dict(r, power_kw=r["power_kw"] or 0) for r in inventory["records"]
                    if r["access"] in permitted and
                    (r["power_kw"] is not None or (include_ac and r["has_ac"]))]
        candidates, raw, weights, meta = data(5,threshold,.25,records=stations)
        a, w = compress(raw,weights)
        costs = np.ones(len(candidates), dtype=int)
        seed = heuristic(a,w,costs,5,density=False)
        picks, value, nodes, _ = solve_budget_branch_bound(a,w,costs,5,seed)
        ids = {candidates[j]["station_id"] for j in picks}
        if main is None:
            main = ids
        analysis.append(dict(profile=label, power_kw=threshold, existing=meta["existing"],
                             candidates=meta["candidates"], baseline_pct=meta["baseline_pct"],
                             greedy_gain=gain(a,w,seed), optimum=value,
                             overlap_with_reference=len(ids & main), search_nodes=nodes))
        print(analysis[-1],flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out,analysis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duckdb",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"results/depth/eligibility.csv")
    args = parser.parse_args()
    compact = ROOT/"data/antalya_eligibility_inventory.json"
    inventory = extract(args.duckdb) if args.duckdb else json.loads(compact.read_text(encoding="utf-8"))
    if args.duckdb:
        compact.write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    run(inventory,args.out)
