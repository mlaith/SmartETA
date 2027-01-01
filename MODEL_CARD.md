# Model card: SmartETA trip-time model

**This card describes version `8f5c1b3b`**, trained on January–June 2024. The retrained version has [its own section](#retrained-version).
Every number comes from a file in `reports/`. Update the card whenever a new model is promoted.

The version id is the start of the MLflow run id, so rebuilding the same model gives it a new id. `reports/bias.json` was made with such a
rebuild, `97a446fb`; running it again with `8f5c1b3b` gave identical numbers.

## Model details

- **What it is:** LightGBM regression trees trained on absolute error (`lightgbm_traffic`), two quantile models for the 80% range,
  and a backup model of the same kind without live traffic.
- **Inputs:** pickup zone, drop-off zone, pickup time, and live traffic from trips that have already ended.
- **Output:** the typical (median) trip time in minutes, an 80% range, the arrival time, the model version and the traffic source used.
- **Made by:** four students for the ITU course YZV 448E, January 2027. Settings: `params.yaml`. Versions: MLflow registry (`smarteta/registry.py`).

## Intended use

- Estimating yellow-taxi trip times between New York taxi zones at booking time, for a course project and a demo.
- **Not for:** emergency or medical transport, judging or paying drivers, setting fares without a human check, other cities, other vehicle
  types, or exact addresses. It learned from 2024 only and has never served real riders.

## Data

- **Training:** January–June 2024, 200,000 sampled trips per month. **Choosing the model and the range margins:** July–August.
  **Test:** September–October. **Simulated production:** November–December.
- **Sources:** NYC TLC yellow-taxi trip records and NOAA hourly airport weather, both public. The TLC received the records from
  technology providers and makes no promise that they are accurate.
- **Who is missing:** 89% of test trips start in Manhattan. Trips by app services, green taxis and other transport are not in the data.

## Results

Minutes, test months (`reports/results_by_slice.csv`, `reports/intervals.json`, `reports/bias.json`):

| Pickup borough | Trips | Mean absolute error | Error / mean trip time | Mean of predicted − real | 80% range covers |
|---|---|---|---|---|---|
| All | 400,000 | 3.90 | 22% | −0.84 | 79.8% |
| Manhattan | 354,930 | 3.57 | 23% | −0.78 | 79.9% |
| Queens | 37,055 | 6.07 | 16% | −1.19 | 78.5% |
| Brooklyn | 6,743 | 7.60 | 26% | −1.49 | 80.7% |
| Bronx | 1,248 | 10.90 | 31% | −2.54 | 82.5% |

Newark (4 trips) and Staten Island (20) have too few trips to judge: do not rely on predictions there.

- **Simulated production:** error 4.02, range covers 79.2% (`reports/replay.json`).
- **What drives a prediction:** the usual time of the route gives 82% of the total split gain, live traffic 7%, the rest is zones and time.

## Retrained version

Version `cd36871d` was trained on January–September, with its range margins set on October. It passed the promotion gate against
`8f5c1b3b`, and so did its backup model. **The September–October results above do not apply to it**, because it has seen those months.
Its results on months it has not seen (`reports/retrain.json`):

| Month | Error, `8f5c1b3b` | Error, `cd36871d` | Mean of predicted − real, `cd36871d` | 80% range covers, `cd36871d` |
|---|---|---|---|---|
| November (decided the promotion) | 3.769 | 3.758 | −0.79 | 80.0% |
| December (only reported) | 4.248 | 4.223 | −1.20 | 78.7% |

The gain is small, and the limits below apply to it too: in December its error was 3.91 in Manhattan and 12.46 in the Bronx.

## Known limits

- **Late trips are under-predicted.** The model gives the typical time: the median error is close to zero (−0.05 minutes). Some trips take
  much longer, so the average trip takes 0.84 minutes longer than predicted, and 2.5 minutes longer on 12 December. Use the upper end
  of the range when being late is costly.
- **The range is an average promise.** It covers about 80% of all trips, but less on hard days: 53% of Queens trips on the
  afternoon and evening of 21 November, even with live traffic working.
- **Live traffic does not help in Brooklyn and the Bronx.**
- **Without live traffic** the backup model answers, with an error of 4.11 instead of 3.90.

## Ethical considerations

- **Fairness:** errors are larger outside Manhattan. We publish them, set the range margin per borough, and refuse a new model that makes
  any borough with at least 500 trips more than 5% worse. Income and ethnic group are not in the data, so we have not tested for
  indirect discrimination through zones.
- **Feedback loop:** if dispatchers act on the predictions, they change which trips happen and how long they take, and the next model learns
  from that. The replay cannot show this effect.
- **Privacy:**
  - The data has no names, but a route with an exact time can point to a person. Do not try to identify anyone.
  - The prediction log holds route, time, prediction and version, without a client address. It stays in the pods, where Kubernetes
    rotates it by size, and is gone when the cluster is deleted. There is **no fixed retention period**.
  - Before real use: set a retention period, limit who can read the log, provide deletion, and have it reviewed under the privacy law
    that applies (GDPR, or KVKK in Türkiye). We have not done a legal review.
- **Security:** inputs are checked and requests are limited per client. There is no login, and `/metrics` is public.

## Monitoring and updates

- Real error, coverage, drift, data age and feature differences are tracked; each alert says how serious it is and what to do (`k8s/prometheus.yaml`).
  In this project the replay program calculates the real error. Nobody is notified yet.
- Retraining is one command started by hand. A new model replaces the old one only after the gate in `smarteta/retrain.py`, then for all requests at once:
  there is no shadow or canary step yet. Rollback is tested (about 9 s).
