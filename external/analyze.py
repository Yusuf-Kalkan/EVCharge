"""Audit the published Korean commercial sessions and produce aggregate benchmarks."""
import csv
import hashlib
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://ndownloader.figshare.com/files/39952252"
DIGEST = "09522f5d04d44a18548ac82c2b993663"
TOURISM = {"restaurant","resort","sightseeing","camping","hotel"}

def write(name,rows):
    with (ROOT/"results"/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def load():
    path=ROOT/"inputs/korea.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL,timeout=60) as response:
            raw=response.read()
        if hashlib.md5(raw).hexdigest()!=DIGEST:
            raise ValueError("Source digest mismatch")
        path.write_bytes(raw)
    assert hashlib.md5(path.read_bytes()).hexdigest()==DIGEST
    with path.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))

def summarize(name, cohort):
    minutes=[r[0] for r in cohort]
    energy=[r[1] for r in cohort]
    quantiles=statistics.quantiles(minutes,n=100,method="inclusive")
    shares=Counter(r[2].hour for r in cohort)
    peak=max(shares,key=shares.get)
    return dict(subset=name,n=len(cohort),mean_minutes=round(statistics.mean(minutes),5),
                p25_minutes=quantiles[24],p50_minutes=quantiles[49],p75_minutes=quantiles[74],
                p90_minutes=quantiles[89],mean_kwh=round(statistics.mean(energy),5),
                p50_kwh=statistics.median(energy),peak_local_hour=peak,
                peak_share=round(shares[peak]/len(cohort),6))

def main():
    (ROOT/"results").mkdir(exist_ok=True)
    raw=load()
    assert len(raw)==72856
    cohorts={"all_fast_positive":[],"fast_25_to_35_kwh":[],"tourism_fast_positive":[],"tourism_fast_25_to_35_kwh":[]}
    source_fast=0
    excluded=Counter()
    for row in raw:
        if row["ChargerType"]!="1":
            continue
        source_fast+=1
        try:
            start=datetime.strptime(row["StartDatetime"],"%Y-%m-%d %H:%M")
            end=datetime.strptime(row["EndDatetime"],"%Y-%m-%d %H:%M")
            duration=float(row["Duration"])
            energy=float(row["Demand"])
        except ValueError:
            excluded["invalid"]+=1
            continue
        if duration<=0 or energy<=0:
            excluded["nonpositive"]+=1
            continue
        if abs((end-start).total_seconds()/60-duration)>1:
            excluded["time_duration_mismatch"]+=1
            continue
        entry=(duration,energy,start)
        cohorts["all_fast_positive"].append(entry)
        comparable=25<=energy<=35
        if comparable:
            cohorts["fast_25_to_35_kwh"].append(entry)
        if row["Location"] in TOURISM:
            cohorts["tourism_fast_positive"].append(entry)
            if comparable:
                cohorts["tourism_fast_25_to_35_kwh"].append(entry)
    assert source_fast==14953
    assert len(cohorts["all_fast_positive"])+sum(excluded.values())==source_fast
    write("korea_service", [summarize(k,v) for k,v in cohorts.items()])
    write("korea_quality",[dict(raw=len(raw),fast=source_fast,used=len(cohorts["all_fast_positive"]),
                                excluded_invalid=excluded["invalid"],excluded_nonpositive=excluded["nonpositive"],
                                excluded_duration_mismatch=excluded["time_duration_mismatch"])])
    write("korea_hourly", [dict(subset=k,daytype="weekend" if weekend else "weekday",hour=hour,
                                arrivals=sum(r[2].hour==hour and (r[2].weekday()>=5)==weekend for r in cohort))
                           for k,cohort in cohorts.items() for weekend in (False,True) for hour in range(24)])

if __name__=="__main__":
    main()
