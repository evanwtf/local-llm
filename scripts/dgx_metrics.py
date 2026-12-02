"""DGX Spark vLLM app-level metrics snapshot from Prometheus, via gcx.

The `DGX Spark` Grafana dashboard draws vLLM's own `vllm:*` series (the server
exposes `/metrics` on :8030 and Prometheus scrapes it). This reads the same
series from the command line so a heartbeat or an issue comment can carry the
app-level numbers -- decode throughput, prefix-cache hit rate, queue depth --
without opening the dashboard. GPU util/power/temp come from `nvidia-smi`
separately (the heartbeat header); this covers the *serving* metrics that
`nvidia-smi` cannot see.

Why gcx and not a direct Prometheus client: the reachable, authenticated door to
these series is Grafana, and `gcx metrics query` is the repo's settled client
for it (see `scripts/mac_dash.py`, `scripts/gpu_utilization.py`). The Python here
is the parse-and-format layer -- tested below against captured gcx JSON -- and
gcx is the transport.

Which metrics, and their caveats:

* **decode (gen) tok/s** -- steady and meaningful at any concurrency. The headline.
* **prefix-cache hit %** -- 5-minute rate; stable enough to quote.
* **running / waiting** -- queue depth; how many streams the server admits vs
  queues (the `max_num_seqs` ceiling shows up here).
* **prefill peak tok/s** -- a windowed max, because prefill is bursty: a spot
  sample lands in a trough between re-prefills and reads near zero.
* **TTFT p50** -- ONLY meaningful under real concurrent load. At concurrency 1
  the histogram is sparse and `histogram_quantile` lands on a high `le` bucket
  boundary (a bogus 48 s), so it is omitted unless `--ttft` is passed.

It also reads **wall power** (#454): the DGX is plugged into a smart plug that
Home Assistant records into InfluxDB -- not Prometheus -- which is the `DGX
Outlet Power` panel on the `dgx-spark-overview` dashboard. That is the whole box
at the outlet (CPU, memory, NVMe, fans, PSU loss), which `nvidia-smi` power, a
GPU-only figure, cannot see: idle after a reboot read 34.7 W at the wall against
about 4 W from `nvidia-smi`. Both the current reading and the peak over the
heartbeat window are reported, because a run's peak draw falls between samples.

The LAN is never emitted; only the metric values are meant for the PUBLIC repo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)

#: The Prometheus datasource behind Grafana (shared with the M5 Max; see
#: `scripts/mac_dash.py` and `docs/dgx-spark-runbook.md`).
DATASOURCE = "uMatQbvMk"

#: gcx reads its token from the environment; a non-interactive shell never
#: sources the profile that exports it, so it is read explicitly here (the
#: `grafana-prometheus-via-gcx` gotcha).
TOKEN_PATH = pathlib.Path.home() / ".config/gcx/token"

#: The InfluxDB datasource behind Grafana that holds Home Assistant's sensors,
#: and the smart-plug entity the DGX is plugged into (#454).
INFLUX_DATASOURCE = "p9FyUovVk"
OUTLET_ENTITY = "dgx_current_consumption"
#: The cluster's worker node has its own plug. The cluster heartbeat must give
#: both outlets and their sum (hardware/Cortex-X925-128GB-GB10-x2 opener, §3a);
#: reading only the head's hid the worker's half of every two-node run.
WORKER_OUTLET_ENTITY = "dgx_2_current_consumption"
#: The Sparks' inlet air: the weather station's indoor sensor, in °F. It sits
#: at the front of the DGX (operator, 2026-10-03). The office AC's own sensor
#: (sensibo_office) is across the room and barely tracks it.
AMBIENT_ENTITY = "evan_s_pws_inside_temperature"
#: How far back to look for its last sample. Home Assistant records the sensor
#: only when the value changes, so a steady room goes quiet: on 2026-10-03 it
#: sat at 74.3 F with no sample for 34 min, and a 30 min window read n/a. On
#: 2026-12-02 it held 68.0 F for over 2 h and a 2 h window read n/a (#1616).
#: The reader gets the point's time too, so a quiet room shows its age.
INLET_WINDOW = "24h"
#: The time column of a gcx Influx table, matched without case: gcx renames
#: Flux's `_time` to `Time` (real output, 2026-12-02), and a raw Flux table
#: calls it `_time`.
TIME_COLUMNS = ("time", "_time")


def _gcx_env() -> dict[str, str]:
    env = dict(os.environ)
    try:
        if TOKEN_PATH.exists():
            env["GRAFANA_TOKEN"] = TOKEN_PATH.read_text().strip()
    except OSError:
        pass
    return env


def query(promql: str) -> str:
    """Raw gcx JSON for one instant query, or `""` if the call fails.

    The subprocess boundary -- the only part that is not unit-tested. Parsing
    lives in `scalar`, which the tests exercise against captured output.
    """
    try:
        out = subprocess.run(
            ["gcx", "metrics", "query", "-d", DATASOURCE, promql, "-o", "json"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=_gcx_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout


def scalar(gcx_json: str) -> float | None:
    """The single value out of a gcx instant-query result, or None if empty.

    gcx returns instant vectors under `value` and range/matrix results under
    `values`; accept either so the same parser serves both query shapes.
    """
    try:
        result = json.loads(gcx_json).get("data", {}).get("result", [])
    except (ValueError, AttributeError):
        return None
    if not result:
        return None
    row = result[0]
    try:
        if "value" in row:
            return float(row["value"][1])
        return float(row["values"][-1][1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def flux_query(flux: str) -> str:
    """Raw gcx JSON for one Flux query against InfluxDB, or `""` on failure.

    Untested subprocess boundary, like `query`. gcx writes its usage hint to
    stderr, so stdout is the result table alone.
    """
    try:
        out = subprocess.run(
            ["gcx", "datasources", "query", INFLUX_DATASOURCE, flux, "-o", "json"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=_gcx_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout


def sensor_flux(entity: str, unit: str, window: str, agg: str) -> str:
    """Flux for one Home Assistant sensor over `window`, reduced by `agg`.

    Home Assistant names each measurement after its unit ("W", "°F").
    """
    return (
        'from(bucket: "home_assistant/autogen")'
        f" |> range(start: -{window})"
        f' |> filter(fn: (r) => r["_measurement"] == "{unit}"'
        f' and r["entity_id"] == "{entity}"'
        ' and r["_field"] == "value")'
        f" |> {agg}()"
    )


def outlet_flux(window: str, agg: str, entity: str = OUTLET_ENTITY) -> str:
    """Flux for the outlet reading over `window`, reduced by `agg` (last/max)."""
    return sensor_flux(entity, "W", window, agg)


def outlet_value(gcx_json: str) -> float | None:
    """The `value` cell of the first row of a gcx Influx table, or None."""
    try:
        table = json.loads(gcx_json)
    except ValueError:
        return None
    if not isinstance(table, dict):
        return None
    columns = table.get("columns") or []
    rows = table.get("rows") or []
    if not rows or "value" not in columns:
        return None
    try:
        return float(rows[0][columns.index("value")])
    except (IndexError, TypeError, ValueError):
        return None


def wall_power(window: str) -> dict[str, float | None]:
    """Outlet watts now (last sample in 10 min) and the peak over `window`,
    for the head and for the cluster's worker."""
    w = WORKER_OUTLET_ENTITY
    return {
        "wall_w": outlet_value(flux_query(outlet_flux("10m", "last"))),
        "wall_peak_w": outlet_value(flux_query(outlet_flux(window, "max"))),
        "worker_wall_w": outlet_value(flux_query(outlet_flux("10m", "last", w))),
        "worker_wall_peak_w": outlet_value(flux_query(outlet_flux(window, "max", w))),
    }


def last_point(gcx_json: str) -> tuple[float, dt.datetime] | None:
    """The latest (value, time) row of a gcx Influx table, as a float and an
    aware datetime, or None if no row has both. A 24 h window can hold two
    series (a tag change), so the first row is not always the latest."""
    try:
        table = json.loads(gcx_json)
    except ValueError:
        return None
    if not isinstance(table, dict):
        return None
    columns = table.get("columns") or []
    rows = table.get("rows") or []
    if not rows or "value" not in columns:
        return None
    vi = columns.index("value")
    lowered = [str(c).lower() for c in columns]
    ti = next((lowered.index(n) for n in TIME_COLUMNS if n in lowered), None)
    points: list[tuple[float, dt.datetime]] = []
    untimed = 0
    for row in rows:
        try:
            value = float(row[vi])
        except (IndexError, TypeError, ValueError):
            continue
        try:
            at = dt.datetime.fromisoformat(row[ti])  # ti None: TypeError
        except (IndexError, TypeError, ValueError):
            at = None
        if at is None or at.tzinfo is None:
            untimed += 1
            continue
        points.append((value, at))
    if untimed:
        logger.warning(
            "%d Influx row(s) have a value but no readable time; columns %s",
            untimed,
            columns,
        )
    return max(points, key=lambda p: p[1]) if points else None


def inlet_air() -> tuple[float, dt.datetime] | None:
    """The inlet air in °F and the time of its last sample in INLET_WINDOW, or
    None. The sample can be hours old: the sensor records only on change."""
    return last_point(
        flux_query(sensor_flux(AMBIENT_ENTITY, "°F", INLET_WINDOW, "last"))
    )


def _sum(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a + b


def _filter(model: str | None) -> str:
    return f'{{model_name="{model}"}}' if model else ""


def snapshot(model: str | None = None, ttft: bool = False) -> dict[str, float | None]:
    """Current vLLM serving metrics. `model` filters by served model name."""
    f = _filter(model)
    snap: dict[str, float | None] = {
        "gen_tps": scalar(query(f"sum(rate(vllm:generation_tokens_total{f}[1m]))")),
        "prefill_peak_tps": scalar(
            query(
                f"max_over_time((sum(rate(vllm:prompt_tokens_total{f}[1m])))[3m:15s])"
            )
        ),
        "prefix_hit_pct": scalar(
            query(
                f"sum(rate(vllm:prefix_cache_hits_total{f}[5m]))"
                f"/sum(rate(vllm:prefix_cache_queries_total{f}[5m]))*100"
            )
        ),
        "running": scalar(query(f"sum(vllm:num_requests_running{f})")),
        "waiting": scalar(query(f"sum(vllm:num_requests_waiting{f})")),
    }
    if ttft:
        snap["ttft_p50_s"] = scalar(
            query(
                f"histogram_quantile(0.5, sum(rate("
                f"vllm:time_to_first_token_seconds_bucket{f}[5m])) by (le))"
            )
        )
    return snap


def _n(v: float | None, fmt: str, dash: str = "n/a") -> str:
    return dash if v is None else fmt.format(v)


def format_line(snap: dict[str, float | None], window: str = "30m") -> str:
    """One-line heartbeat summary. Pure: tested against fixed dicts.

    The wall-power prefix appears only when the snapshot carries it, so a
    vLLM-only snapshot formats exactly as before.
    """
    prefix = ""
    if "worker_wall_w" in snap:
        # A pair sum is n/a unless both plugs answered: half a pair is not a pair.
        head, worker = snap.get("wall_w"), snap.get("worker_wall_w")
        prefix = (
            f"outlet {_n(head, '{:.0f}')} W + {_n(worker, '{:.0f}')} W"
            f" = {_n(_sum(head, worker), '{:.0f}')} W pair"
            f" ({window} peak {_n(snap.get('wall_peak_w'), '{:.0f}')} W"
            f" + {_n(snap.get('worker_wall_peak_w'), '{:.0f}')} W) | "
        )
    elif "wall_w" in snap:
        prefix = (
            f"wall {_n(snap.get('wall_w'), '{:.0f}')} W"
            f" ({window} peak {_n(snap.get('wall_peak_w'), '{:.0f}')} W) | "
        )
    parts = [
        f"decode {_n(snap.get('gen_tps'), '{:.0f}')} tok/s",
        f"prefix-hit {_n(snap.get('prefix_hit_pct'), '{:.0f}')}%",
        f"running {_n(snap.get('running'), '{:.0f}')}/waiting {_n(snap.get('waiting'), '{:.0f}')}",
        f"prefill peak {_n(snap.get('prefill_peak_tps'), '{:.0f}')} tok/s",
    ]
    if "ttft_p50_s" in snap:
        parts.append(f"TTFT p50 {_n(snap.get('ttft_p50_s'), '{:.2f}')}s")
    return prefix + "vLLM: " + ", ".join(parts)


def main(argv: list[str] | None = None) -> int:
    logs.configure()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", help="filter to one served model_name")
    p.add_argument(
        "--ttft",
        action="store_true",
        help="include TTFT p50 (only meaningful under concurrent load)",
    )
    p.add_argument("--json", action="store_true", help="emit the raw snapshot dict")
    p.add_argument(
        "--window",
        default="30m",
        help="window for the wall-power peak (default 30m, the heartbeat cadence)",
    )
    p.add_argument(
        "--no-wall", action="store_true", help="skip the smart-plug wall-power reading"
    )
    args = p.parse_args(argv)
    snap = snapshot(model=args.model, ttft=args.ttft)
    if not args.no_wall:
        snap = {**wall_power(args.window), **snap}
    if args.json:
        print(json.dumps(snap))
    else:
        print(format_line(snap, window=args.window))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
