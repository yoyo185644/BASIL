"""Generate a tiny OpenRCA-format dataset with injected faults, for smoke tests only.

  python tests/make_synthetic.py <out_dir>      # writes <out_dir>/{Telecom,Bank,Market/cloudbed-1,Market/cloudbed-2}

The files follow OpenRCA's directory layout and column names, so the whole pipeline can be exercised without downloading
the benchmark. Scores obtained on this data are meaningless.
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

TZ = timezone(timedelta(hours=8))
FIELDS = {1: "t", 2: "r", 3: "c", 4: "tr", 5: "tc", 6: "cr", 7: "tcr"}
HOURS = 9  # telemetry covers 00:00-09:00 of the day

# system -> day, faults (start minute, length, component, KPI, value during the fault, reason)
SYSTEMS = {
    "Telecom": ("2020_04_11", [
        (131, 9, "os_018", "CPU_util_pct", 93, "CPU fault"), (193, 8, "db_003", "Sess_Connect", 480, "db connection limit"),
        (252, 9, "docker_005", "container_cpu_used", 95, "CPU fault"), (317, 8, "os_020", "Sent_queue", 60, "network delay"),
        (372, 9, "db_007", "On_Off_State", 0, "db close"), (400, 8, "docker_002", "container_cpu_used", 90, "CPU fault")]),
    "Bank": ("2021_03_04", [
        (131, 9, "Mysql02", "OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc", 97, "high memory usage"),
        (193, 8, "Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil", 95, "high CPU usage"),
        (252, 9, "Redis02", "OSLinux-OSLinux_NETWORK_NETWORK_TCP-FIN-WAIT", 80, "network packet loss"),
        (317, 8, "IG01", "JVM-Operating System_7779_JVM_JVM_CPULoad", 0.9, "high JVM CPU load"),
        (372, 9, "MG02", "OSLinux-CPU_CPU_CPUCpuUtil", 91, "high CPU usage"),
        (400, 8, "Tomcat03", "OSLinux-OSLinux_NETWORK_ens160_NETInErr", 40, "network packet loss")]),
    "Market/cloudbed-1": ("2022_03_20", [
        (131, 9, "node-3", "system.cpu.pct_usage", 95, "node CPU load"), (193, 8, "adservice-1", "container_cpu_usage_seconds", 9, "container CPU load"),
        (252, 9, "cartservice", "container_memory_usage_MB", 900, "container memory load"),
        (317, 8, "frontend-2", "container_network_receive_packets_dropped.eth0", 50, "container packet loss"),
        (372, 9, "node-5", "system.disk.used", 990, "node disk space consumption"),
        (400, 8, "emailservice-0", "container_fs_writes./dev/vda", 700, "container write I/O load")]),
}
SYSTEMS["Market/cloudbed-2"] = SYSTEMS["Market/cloudbed-1"]


def kpis(system, comp):
    """KPI -> (baseline, noise) of one component."""
    if system == "Telecom":
        if comp.startswith("os"): return {"CPU_util_pct": (20, 2), "Memory_used_pct": (50, 1), "Sent_queue": (0, 0), "ICMP_ping": (1, 0)}
        if comp.startswith("docker"): return {"container_cpu_used": (25, 2), "container_mem_used": (59, 1)}
        return {"Sess_Connect": (100, 5), "On_Off_State": (1, 0), "tnsping_result_time": (3, .3)}
    if system == "Bank":
        k = {"OSLinux-CPU_CPU_CPUCpuUtil": (22, 2), "OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc": (55, 1),
             "OSLinux-OSLinux_NETWORK_NETWORK_TCP-FIN-WAIT": (0, 0), "OSLinux-OSLinux_NETWORK_ens160_NETInErr": (0, 0)}
        if comp[:2] in ("IG", "MG", "To"): k["JVM-Operating System_7779_JVM_JVM_CPULoad"] = (.1, .01)
        return k
    if comp.startswith("node"): return {"system.cpu.pct_usage": (18, 2), "system.disk.used": (400, 1), "system.mem.used": (60, 1), "system.io.r_s": (5, 1)}
    return {"container_cpu_usage_seconds": (1, .1), "container_memory_usage_MB": (120, 2), "container_fs_writes./dev/vda": (30, 3),
            "container_network_receive_packets_dropped.eth0": (0, 0)}


SERVICES = ["frontend", "shippingservice", "checkoutservice", "currencyservice", "adservice", "emailservice", "cartservice",
            "productcatalogservice", "recommendationservice", "paymentservice"]


def components(system):
    if system == "Telecom":
        return [f"os_{i:03d}" for i in range(1, 23)] + [f"docker_{i:03d}" for i in range(1, 9)] + [f"db_{i:03d}" for i in range(1, 14)]
    if system == "Bank":
        return ["apache01", "apache02", "Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04", "MG01", "MG02", "IG01", "IG02", "Mysql01", "Mysql02", "Redis01", "Redis02"]
    return [f"node-{i}" for i in range(1, 7)] + [s + x for s in SERVICES for x in ("-0", "-1", "-2", "2-0")]


def hit(comp, target):
    return comp == target or comp in (target + "-0", target + "-1", target + "-2", target + "2-0")


def build(root, system):
    rng = np.random.default_rng(7)
    day, faults = SYSTEMS[system]
    d0 = datetime.strptime(day, "%Y_%m_%d").replace(tzinfo=TZ); t0 = int(d0.timestamp())
    base = os.path.join(root, system); tele = os.path.join(base, "telemetry", day)
    for s in ("metric", "trace") + (() if system == "Telecom" else ("log",)):
        os.makedirs(os.path.join(tele, s), exist_ok=True)
    mins = np.arange(HOURS * 60); sec = t0 + mins * 60
    comps = components(system)

    def active(c, m):
        return [f for f in faults if hit(c, f[2]) and f[0] <= m < f[0] + f[1]]

    # ---- metrics ----
    parts = {}
    for i, c in enumerate(comps):
        for k, (b, s) in kpis(system, c).items():
            v = b + rng.normal(0, 1, len(mins)) * s
            for st, ln, fc, fk, fv, _ in faults:
                if hit(c, fc) and fk == k:
                    v[st:st + ln] = fv
            kind = ("node" if c.startswith(("os", "node")) else "service" if c.startswith("db") else "container")
            cid = f"node-{i % 6 + 1}.{c}" if system.startswith("Market") and kind == "container" else c
            f = {"cmdb_id": cid, "timestamp": sec * 1000 if system == "Telecom" else sec, "value": np.round(v, 4)}
            f["name" if system == "Telecom" else "kpi_name"] = k
            parts.setdefault(kind, []).append(pd.DataFrame(f))
    for kind, p in parts.items():
        pd.concat(p).to_csv(os.path.join(tele, "metric", f"metric_{kind}.csv"), index=False)
    slow = np.array([any(f[0] <= m < f[0] + f[1] for f in faults) for m in mins])
    mrt = np.where(slow, 900, 300) + rng.normal(0, 10, len(mins)); sr = np.where(slow, 80.0, 100.0)
    if system == "Telecom":
        pd.DataFrame({"serviceName": "osb_001", "startTime": sec * 1000, "avg_time": mrt.round(1), "num": 100, "succee_num": sr.astype(int),
                      "succee_rate": sr / 100}).to_csv(os.path.join(tele, "metric", "metric_app.csv"), index=False)
    elif system == "Bank":
        pd.DataFrame({"timestamp": sec, "rr": 100.0, "sr": sr, "cnt": 22, "mrt": mrt.round(1), "tc": "ServiceTest1"}).to_csv(
            os.path.join(tele, "metric", "metric_app.csv"), index=False)
    else:
        pd.DataFrame({"service": "frontend-http", "timestamp": sec, "rr": 100.0, "sr": sr, "mrt": mrt.round(1), "count": 61}).to_csv(
            os.path.join(tele, "metric", "metric_service.csv"), index=False)
        mesh = [pd.DataFrame({"timestamp": sec, "cmdb_id": f"{s}-{r}.destination.frontend.{s}", "value": (20 + rng.normal(0, 1, len(mins))).round(3),
                              "kpi_name": "istio_request_duration_milliseconds.grpc.200.0.0"}) for s in SERVICES[1:] for r in range(2)]
        pd.concat(mesh).to_csv(os.path.join(tele, "metric", "metric_mesh.csv"), index=False)

    # ---- traces: a fixed call graph, two calls per edge and minute ----
    if system == "Telecom":
        edges = [("osb_001", f"docker_{i:03d}") for i in range(1, 9)] + [(f"docker_{i:03d}", f"db_{(i % 13) + 1:03d}") for i in range(1, 9)]
    elif system == "Bank":
        edges = [("IG01", "Tomcat01"), ("IG02", "Tomcat02"), ("MG01", "Tomcat03"), ("MG02", "Tomcat04")] + [(f"Tomcat0{i}", "dockerA2") for i in range(1, 5)]
    else:
        edges = [(f"frontend-{r}", f"{s}-{r}") for s in SERVICES[1:] for r in range(3)]
    rows = []
    for m in mins:
        for j, (a, b) in enumerate(edges):
            for q in range(2):
                f = active(a, m) or active(b, m)
                dur = (40 if f else 8) + float(rng.normal(0, .5)); t = int((t0 + m * 60 + q * 30) * 1000) + j
                p, s = f"p{m}_{j}_{q}", f"s{m}_{j}_{q}"
                if system == "Telecom":
                    is_db = b.startswith("db")
                    rows.append(dict(callType="JDBC" if is_db else "CSF", startTime=t, elapsedTime=round(dur, 2), success=not (f and q), traceId=p, id=p,
                                     pid="None", cmdb_id=a, dsName=b if is_db else "", serviceName="" if is_db else "csf_001"))
                    if not is_db:
                        rows.append(dict(callType="RemoteProcess", startTime=t, elapsedTime=round(dur, 2), success=True, traceId=p, id=s, pid=p, cmdb_id=b,
                                         dsName="", serviceName="csf_001"))
                elif system == "Bank":
                    rows += [dict(timestamp=t, cmdb_id=a, parent_id="", span_id=p, trace_id=p, duration=round(dur + 2, 2)),
                             dict(timestamp=t, cmdb_id=b, parent_id=p, span_id=s, trace_id=p, duration=round(dur, 2))]
                else:
                    rows += [dict(timestamp=t, cmdb_id=a, span_id=p, trace_id=p, duration=round(dur + 2, 2), type="rpc", status_code=0, operation_name="call", parent_span=""),
                             dict(timestamp=t, cmdb_id=b, span_id=s, trace_id=p, duration=round(dur, 2), type="rpc", status_code=13 if f and q else 0,
                                  operation_name="serve", parent_span=p)]
    pd.DataFrame(rows).to_csv(os.path.join(tele, "trace", "trace_span.csv"), index=False)

    # ---- logs ----
    if system != "Telecom":
        lg = []
        for c in comps:
            if c.startswith("node"):
                continue
            for m in mins:
                lg.append((int(t0 + m * 60), c, f"INFO request {m} handled in {m % 7} ms"))
                if active(c, m):
                    lg += [(int(t0 + m * 60 + s), c, f"ERROR timeout while calling upstream id={m}{s}") for s in range(4)]
        L = pd.DataFrame(lg, columns=["timestamp", "cmdb_id", "value"])
        L.insert(0, "log_id", [f"l{i}" for i in range(len(L))]); L.insert(3, "log_name", "application")
        L.to_csv(os.path.join(tele, "log", "log_service.csv"), index=False)

    # ---- queries: every fault asked with every task type, plus one two-failure query ----
    qs, rec = [], []

    def ask(task, fs, a, b):
        need = FIELDS[task]; sp = []
        for i, f in enumerate(fs):
            w = "only" if len(fs) == 1 else f"{i + 1}-th"; dt = (d0 + timedelta(minutes=f[0])).strftime("%Y-%m-%d %H:%M:%S")
            if "t" in need: sp.append(f"The {w} root cause occurrence time is within 1 minutes (i.e., <=1min) of {dt}")
            if "c" in need: sp.append(f"The {w} predicted root cause component is {f[2]}")
            if "r" in need: sp.append(f"The {w} predicted root cause reason is {f[5]}")
        what = ", ".join({"t": "root cause occurrence datetime", "c": "root cause component", "r": "root cause reason"}[x] for x in need)
        ta, tb = d0 + timedelta(minutes=a), d0 + timedelta(minutes=b)
        n = "one failure" if len(fs) == 1 else "two failures"
        qs.append(dict(task_index=f"task_{task}", scoring_points="\n".join(sp) + "\n",
                       instruction=f"On {ta:%B} {ta.day}, {ta.year}, within the time range of {ta:%H:%M} to {tb:%H:%M}, there was {n} "
                                   f"in the system. Please identify the {what}."))
        f = fs[0]; dt = d0 + timedelta(minutes=f[0])
        rec.append(dict(level="node" if f[2].startswith(("os", "node")) else "pod", component=f[2], timestamp=int(dt.timestamp()),
                        datetime=dt.strftime("%Y-%m-%d %H:%M:%S"), reason=f[5]))

    for i, f in enumerate(faults):
        a = f[0] // 30 * 30
        for task in range(1, 8) if i < 2 else (1 + i % 7, 7):
            ask(task, [f], a, a + 30)
    ask(7, faults[4:6], 360, 420)
    pd.DataFrame(qs)[["task_index", "instruction", "scoring_points"]].to_csv(os.path.join(base, "query.csv"), index=False)
    pd.DataFrame(rec).to_csv(os.path.join(base, "record.csv"), index=False)
    print("wrote", base, len(qs), "queries")


if __name__ == "__main__":
    for name in SYSTEMS:
        build(sys.argv[1], name)
