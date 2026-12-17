# EVCharge

Optimization models for deciding where to upgrade electric vehicle charging infrastructure in Antalya and along its intercity corridors.

EVCharge evaluates three decisions: expanding residential access, allocating shared corridor capacity, and selecting an investment portfolio under uncertain utilization. The models share a study network. Each answers a different planning question and uses its own objective and budget.

![Antalya charging study overview with residential coverage and investment sensitivity](docs/overview.png)

## Where the model places upgrades in Antalya

![Antalya maps comparing five selected charging-station upgrades at 3, 5, and 8 km with the max-min plan](docs/antalya-selected-sites.png)

*Stars mark the five charging stations selected for upgrades in each plan. Dark dots show existing sites rated at 150 kW or more, and pale cells show WorldPop population demand. The first three panels optimize for a single service radius. The max-min panel shows a single plan chosen to retain coverage gains across six tested radii. Figure from the Antalya case study.*

## Where the corridor model selects upgrades

![Intercity routes and six charging sites selected for upgrades at budget index 100](docs/antalya-corridor-map.png)

The expanded MILP evaluates 562 candidate sites and assigns upgrades to six, including three outside Antalya. The map shows all 29 modeled routes (58 travel directions). The inset separates the two selected sites northwest of Antalya. The table lists modeled socket counts after each upgrade. The portfolio uses 98.10 of 100 cost-index units and scores 50.34 out of 100.

## What the case study found

| Decision | Method | Antalya result |
|---|---|---|
| Residential access | Weighted maximum coverage and max-min MILP | Five upgrades at 5 km add modeled access for **107,726 residents**. Across six radii, the max-min plan retains **82.3%** of the radius-specific optimal gain in its worst case, versus **72.6%** for the fixed 5 km plan. |
| Intercity service | Shared-capacity MILP with independent Dinic replay | Across **58 travel directions**, the budget-100 planning score rises from **47.78 to 50.34**. The expanded candidate pool's reported relative optimality gap is approximately **0.0095%** at this budget. |
| Investment | Competitive portfolio enumeration with queue and utilization limits | At **4 TL/kWh** net margin, deferral is optimal at all tested utilization ceilings through **25%**. Some **30%** scenarios support investment. The uncapped reference reaches **3.89 million TL** NPV. |

The figures are outputs of specific study scenarios. Population measures modeled accessibility. Demand, electrical capacity and financial inputs include scenario assumptions.

## Run the public example

Python 3.14 and the pinned dependencies are the archived study environment. The public example needs no API key or station data.

~~~bash
git clone https://github.com/Yusuf-Kalkan/EVCharge.git
cd EVCharge
python -m venv .venv
~~~

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell, then run:

~~~bash
python -m pip install -r requirements.txt
python examples/synthetic_study.py
python -m unittest discover
~~~

The example runs the project's coverage, max-min, flow, queue and cash-flow primitives on synthetic inputs. The [benchmark CSVs](benchmarks/) hold aggregate results from the Antalya study, separate from the demonstration.

## Repository guide

| Path | Contents |
|---|---|
| [run.py](run.py), [extended.py](extended.py), [depth.py](depth.py) | Coverage models, radius uncertainty, one-loss resilience and unequal-cost optimization |
| [corridor/](corridor/) | Demand scenarios, queue-based capacity, joint MILP and event simulation |
| [investment/](investment/) | Competitive demand allocation, investment choices and sensitivity to occupancy, cost and growth |
| [benchmarks/](benchmarks/) | Aggregate results for planning comparisons |
| [docs/study.md](docs/study.md) | Model assumptions, result interpretation and data attribution |
| [Yusuf-Kalkan/EVCharge-pipeline](https://github.com/Yusuf-Kalkan/EVCharge-pipeline) | Companion station-data pipeline |

## Reproducing the Antalya case

This public repository contains the research code, a standalone synthetic example and aggregate results. The full Antalya run requires the separately held study archive, including its frozen source snapshots. If you already have authorized access to that archive, extract it into a separate working directory and run `python reproduce.py --skip-paper` there. This keeps source datasets and row-level extracts outside the public Git working tree.

## Author

Yusuf Kalkan. See [CITATION.cff](CITATION.cff) for citation metadata.
