# Antalya case study

## Residential access

The study starts with an existing public 150 kW+ DC network. Candidate upgrades receive credit for population cells outside this network's radius. A covered cell contributes its weight once, even when several selected sites serve it. The study compares weighted coverage MILP results with marginal-gain greedy, random and standalone rankings. Separate experiments use an unequal effort index, allow one planned upgrade to fail, and optimize the worst share of the radius-specific attainable gain across service radii.

The 5 km result refers to great-circle access, with an OSRM sample used to examine the difference from driving distance. Population-weight sensitivity includes district calibration and alternate spatial allocations. None of these measures identifies observed charging customers.

## Intercity corridors

Road directions and existing/candidate stops form a network. The model qualifies directions through gaps between active stops and shares each physical group's service capacity across all eligible directions. An Erlang-C queue assumption turns concurrent port counts and session duration into an hourly service limit. The placement objective is an equally weighted combination of the worst and average scenario service shares. Dinic validates the maximum flow of each fixed selected portfolio. Solver bounds quantify how far a feasible portfolio can be from the placement objective's optimum in the specified candidate pool.

The published corridor benchmark includes both a shortlist and an expanded pool. Solver status 1 denotes a time-limited result in the reported archive. The corridor budget is an index and has no TL interpretation.

## Investment scenarios

Local and transit demand compete across stations. The model allocates demand by relative attraction, accounts for throughput, and discounts incremental cash flow over ten years at a 12% real rate. It compares nonempty portfolios with an empty portfolio worth zero. A utilization ceiling limits the number of sessions the model can credit; it is not a forecast that the ceiling will be reached. The reported national DC equivalent use and UK high-power reference are context for stress scenarios.

The common-footprint comparison assigns two additional sockets per site across plans with different numbers of sites and spending. Local population demand is modeled within Antalya. Outside-Antalya resident demand, site-level power availability and acquisition costs would be needed for deployment decisions.

## Data and attribution

The public benchmark files contain selected aggregate outputs, without site identities, provider records, individual routes or a station export. The synthetic example is independent of these data.

| Source | Role in the case study |
|---|---|
| [VeriApi.Pro](https://veriapi.pro/) and the [EVCharge pipeline](https://github.com/Yusuf-Kalkan/EVCharge-pipeline) | Recorded station and connector inventory |
| [WorldPop](https://doi.org/10.5258/SOTON/WP00840), [geoBoundaries](https://www.geoboundaries.org/), [TÜİK](https://data.tuik.gov.tr/) | Population grid, administrative boundaries and district population or fleet context |
| [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) and [OSRM](https://project-osrm.org/) | Road geometries, routing and selected auxiliary geospatial information |
| [Karayolları Genel Müdürlüğü](https://www.kgm.gov.tr/) and [EPDK](https://www.epdk.gov.tr/) | Traffic and commercial charging statistics used in scenario construction |
| [UK Department for Transport](https://www.gov.uk/government/statistics/electric-chargepoint-analysis-2017-local-authority-rapids) | Historical charging profile used for time-of-day sensitivity |

Third-party inputs retain their original terms and attribution. This repository does not grant rights to redistribute third-party data.
