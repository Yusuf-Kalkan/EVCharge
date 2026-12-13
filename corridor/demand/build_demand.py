"""Hourly charging-arrival scenarios for the frozen, 29-route Antalya catalog."""
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATE_ROUTES = {
    "D350_Korkuteli": ("aydin_via_denizli", "bodrum_via_mugla", "elmali_highlands", "izmir_via_denizli",
                       "izmir_via_mugla", "manisa_via_denizli", "marmaris_via_fethiye", "mugla_inland",
                       "mugla_via_denizli", "usak_via_denizli", "west_inland_to_denizli", "west_inland_to_fethiye"),
    "D400_kıyı_batı": ("mugla_coastal", "west_coastal_to_fethiye"),
    "D650_Bucak": ("afyon_via_burdur", "burdur_north", "eskisehir_via_afyon", "isparta_via_burdur",
                   "kütahya_via_afyon", "usak_via_dinar"),
    "D685_Dereboğazı": ("afyon_via_isparta", "isparta_direct"),
    "D400_doğu": ("karaman_inland", "karaman_via_konya", "konya_akseki", "konya_akseki_via_kizilot",
                  "konya_derebucak", "mersin_coastal", "mersin_via_karaman"),
}
GATES = {route: gate for gate, routes in GATE_ROUTES.items() for route in routes}
SCENARIOS = (
    ("neutral_weekday", "weekday", "neutral", 1.00, 0.50, 0.12, 8, 17, "destination_mix"),
    ("summer_weekend", "weekend", "relative", 1.00, 0.55, 0.12, 10, 18, "destination_mix"),
    ("holiday_departure", "weekend", "raw", 1.30, 0.70, 0.22, 9, 18, "destination_mix"),
    ("holiday_return", "weekend", "raw", 1.30, 0.30, 0.22, 9, 18, "destination_mix"),
    ("summer_overlap_bound", "weekend", "relative", 1.00, 0.55, 0.12, 10, 18, "one_gate_proxy"),
    ("summer_full_variants", "weekend", "relative", 1.00, 0.55, 0.12, 10, 18, "all_variants"),
)
CAPTURE_SHARE = 0.05

def read(name):
    with (ROOT / "inputs" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (ROOT / "results" / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def peak_profile(observed, center, peak):
    """Blend a historical analogue with a narrow, explicit directional peak."""
    anchor = tuple(math.exp(-0.5 * ((h - center) / 1.15) ** 2) for h in range(24))
    kernel = tuple(x / sum(anchor) for x in anchor)
    alpha = (peak - observed[center]) / (kernel[center] - observed[center])
    if not 0 <= alpha <= 1:
        raise ValueError(f"Cannot anchor peak {peak} at hour {center}.")
    profile = tuple((1 - alpha) * obs + alpha * k for obs, k in zip(observed, kernel))
    assert math.isclose(sum(profile), 1) and math.isclose(max(profile), peak)
    return profile

def main():
    (ROOT / "results").mkdir(exist_ok=True)
    route_rows = sorted(read("direction_capacity"), key=lambda r: (r["route"], r["direction"]))
    route_directions = {(r["route"], r["direction"]) for r in route_rows}
    assert len(route_rows) == len(route_directions) == 58
    assert set(GATES) == {r["route"] for r in route_rows}
    destination_routes = defaultdict(set)
    proxies = defaultdict(list)
    for row in route_rows:
        destination_routes[row["destination"]].add(row["route"])
        proxies[row["route"]].append(float(row["proxy_car_yogt"]))
    assert len(destination_routes) == 18 and all(len(v) == 2 for v in proxies.values())
    # Average the two data joins before applying an explicit direction split.
    route_proxy = {route: sum(values)/2 for route, values in proxies.items()}
    destination_proxy = {dest: sum(route_proxy[r] for r in variants)/len(variants)
                         for dest, variants in destination_routes.items()}
    gate_proxy = {gate: max(route_proxy[r] for r in routes) for gate, routes in GATE_ROUTES.items()}
    season = next(row for row in read("antalya_season_comparison") if row["year"] == "2026")
    factors = {"neutral": 1., "relative": float(season["relative_tr_share_ratio"]),
               "raw": float(season["raw_daily_energy_ratio"])}
    latest_stock = max(read("tuik_passenger_car_stock"), key=lambda row: row["month"])
    ev_share = float(latest_stock["electric_share_pct"])/100
    uk = {(r["day_type"], int(r["hour"])):int(r["sessions"]) for r in read("uk_rapid_hour_counts")}
    assert len(uk) == 48 and sum(uk.values()) == 108746
    templates = {}
    for typ in ("weekday","weekend"):
        values = tuple(uk[typ,h] for h in range(24))
        templates[typ] = tuple(x/sum(values) for x in values)

    output, summary, profiles, gate_audit = [], [], [], []
    for name, typ, season_name, day_multiplier, outbound, peak, out_hour, in_hour, mix in SCENARIOS:
        nominal = {r["route"]: route_proxy[r["route"]] /
                   (1 if mix == "all_variants" else len(destination_routes[r["destination"]]))
                   for r in route_rows}
        if mix != "all_variants":
            for destination, members in destination_routes.items():
                assert math.isclose(sum(nominal[r] for r in members), destination_proxy[destination])
        for gate, members in GATE_ROUTES.items():
            raw = sum(nominal[r] for r in members)
            shrink = min(1, gate_proxy[gate]/raw) if mix == "one_gate_proxy" else 1
            for r in members:
                nominal[r] *= shrink
            gate_audit.append(dict(scenario=name, gate=gate, summed_proxy_before=round(raw,5),
                                   scenario_gate_reference=round(gate_proxy[gate],5), applied_factor=round(shrink,8),
                                   summed_proxy_after=round(sum(nominal[r] for r in members),5)))
            if mix == "one_gate_proxy":
                assert sum(nominal[r] for r in members) <= gate_proxy[gate] + 1e-8

        daily_by_direction = defaultdict(float)
        hourly_by_hour = defaultdict(float)
        hourly_profiles = {d: peak_profile(templates[typ], h, peak)
                           for d, h in (("forward",out_hour),("reverse",in_hour))}
        expected = sum(nominal.values())*ev_share*CAPTURE_SHARE*factors[season_name]*day_multiplier
        for direction, profile in hourly_profiles.items():
            profiles.extend(dict(scenario=name,direction=direction,hour=h,share=round(p,10)) for h,p in enumerate(profile))
        for row in route_rows:
            route, direction = row["route"], row["direction"]
            share = outbound if direction == "forward" else 1-outbound
            daily = nominal[route]*ev_share*CAPTURE_SHARE*factors[season_name]*day_multiplier*share
            daily_by_direction[direction] += daily
            for hour, fraction in enumerate(hourly_profiles[direction]):
                value = round(daily*fraction,8)
                hourly_by_hour[hour] += value
                output.append(dict(scenario=name,hour=hour,route=route,direction=direction,arrivals_per_hour=value,
                                   destination=row["destination"], approach=GATES[route], historical_template=typ,
                                   daily_route_direction_arrivals=round(daily,8), traffic_evidence=row["traffic_evidence"]))
        assert math.isclose(sum(daily_by_direction.values()), expected, abs_tol=1e-9)
        assert math.isclose(sum(hourly_by_hour.values()), expected, abs_tol=1e-5)
        assert math.isclose(daily_by_direction["forward"]/expected, outbound)
        top = max(hourly_by_hour, key=hourly_by_hour.get)
        summary.append(dict(scenario=name, direction_share_forward=outbound, relative_day_multiplier=day_multiplier,
                            epdk_multiplier=factors[season_name], peak_share_per_direction=peak,
                            peak_hour_network=top, peak_arrivals_per_hour=round(hourly_by_hour[top],6),
                            daily_arrivals=round(expected,6), mix=mix, capture_share=CAPTURE_SHARE, ev_stock_share=ev_share))
    assert len(output) == len(SCENARIOS)*24*58
    assert len(output) == len({(r["scenario"],r["hour"],r["route"],r["direction"]) for r in output})
    write("hourly_demand",output)
    write("scenario_summary",summary)
    write("hourly_profiles",profiles)
    write("approach_overlap",gate_audit)
    print(f"{len(output)} scenario-hour-route-direction rows")

if __name__ == "__main__":
    main()
