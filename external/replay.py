"""Replay existing 29-route portfolios with externally anchored sensitivities."""
import csv
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent/"corridor"
sys.path.insert(0,str(PROJECT/"joint"))
import model
from flow import throughput

D685={"isparta_direct","afyon_via_isparta"}
ORIGINAL_DAY_FACTOR=1.24116*1.30
LOCAL_DAY_FACTOR=1.80

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

class Replay(model.Network):
    def __init__(self,capacity,demand,minutes,local,cabinet):
        super().__init__(capacity,demand)
        self.minutes=minutes
        self.local=local
        self.cabinet=cabinet

    def traffic(self,case,shock):
        base,closed=super().traffic(case,shock)
        if self.local and case[0].startswith("holiday"):
            base=tuple(round(value*LOCAL_DAY_FACTOR/ORIGINAL_DAY_FACTOR) if model.KEYS[i][0] in D685 else value
                       for i,value in enumerate(base))
        return base,closed

    def site_states(self,portfolio,case,label,shock):
        base,old_station,old_rate=self.base_site_states(case[1],label,shock)
        capacities,by_station=base.copy(),old_station.copy()
        hot=shock in ("partial_port_heat","compound_heat_area_road")
        for sid,n in portfolio:
            group=self.groups[sid]
            if group in self.removed[shock]:
                continue
            n=max(1,n-1) if hot else n
            affected=sid in (3971,18838)
            power=min(136 if hot else 160, self.cabinet/n) if affected else (136 if hot else 160)
            # The energy/power floor avoids crediting more power than the cabinet allows.
            service=max(self.minutes*(1.18 if hot else 1),60*29.24845/power)
            rate=throughput(n,service)
            if rate>=old_rate.get(sid,0):
                by_station[sid]=n,power
                capacities[group]=max(capacities.get(group,0),rate)
        return capacities,by_station

def main():
    result={r["subset"]:r for r in read(ROOT/"results/korea_service.csv")}
    comparable=result["fast_25_to_35_kwh"]
    studies=[("epdk_baseline",model.SERVICE,False,640),
             ("derebogazi_holiday",model.SERVICE,True,640),
             ("korea_matching_energy_mean",float(comparable["mean_minutes"]),False,640),
             ("joint_matching_energy_mean",float(comparable["mean_minutes"]),True,640),
             ("joint_tail_60_min",float(comparable["p90_minutes"]),True,640),
             ("joint_tail_60_min_360kw",float(comparable["p90_minutes"]),True,360)]
    original={}
    for r in read(PROJECT/"joint/results/investment_sites.csv"):
        if r["budget_index"]=="100":
            original.setdefault(r["portfolio"],{})[int(r["site_id"])]=int(r["ports"])
    original["berrak_swap"]={sid:n for sid,n in original["robust_search"].items() if sid!=3971}|{18838:4}
    capacity=model.load_capacity()
    demand=model.load_demand()
    output=[]
    for study,minutes,local,cabinet in studies:
        net=Replay(capacity,demand,minutes,local,cabinet)
        for name,plan in original.items():
            for day,shock in (("summer_weekend","normal"),("holiday_departure","normal"),
                              ("holiday_departure","compound_heat_area_road"),("holiday_return","korkuteli_operator")):
                for label in ("documented_floor","cautious_existing"):
                    case=net.peak[day]
                    joint,service,total,_=net.score(model.portfolio_tuple(plan),case,label,shock)
                    output.append(dict(study=study,portfolio=name,day=day,hour=case[1],shock=shock,
                                       capacity_case=label,service_minutes=minutes,local_ratio_replaced=local,
                                       cabinet_cap_at_3971_or_18838_kw=cabinet,demand_per_hour=total/1000,
                                       served_per_hour=service/1000,joint_pct=round(100*joint/total,4)))
    assert len(output)==144
    with (ROOT/"results/portfolio_replay.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(len(output),"network comparisons")

if __name__=="__main__":
    main()
