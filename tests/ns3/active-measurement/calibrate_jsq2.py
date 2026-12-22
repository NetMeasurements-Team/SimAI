#!/usr/bin/env python3
"""Automatic SpraySense JSQ2 sensitivity (SS_SENSITIVITY) and Pmin calibrator.

Supports both 2-tier Leaf-Spine and 3-tier Fat-Tree (Clos) topologies, as well as
any custom topo.txt. Implements the offline calibration procedure from SpraySense §5.3:
  1. Runs a clean baseline simulation on the target topology with SR_SPRAY_MODE JSQ2.
  2. Measures the empirical Z-score distribution (worst healthy z_min and empirical
     variance ratio c = std(z)) and effective per-flow split factor k from run.meas.csv.
  3. Recommends a topology-specific SS_SENSITIVITY (s) and per-loss-rate
     SS_MIN_PKTS_PER_PATH (Pmin) + flow size table.
  4. Optionally verifies the calibrated parameters against an injected Tier-1<->Tier-2
     fabric link loss (--verify-loss).

Stdlib only.
"""
import argparse
import math
import os
import shutil
import statistics
import subprocess
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / 'tests/ns3/common'


def parse_topo(topo_path: Path):
    lines = [l.strip() for l in topo_path.read_text().splitlines() if l.strip()]
    hdr = lines[0].split()
    n_nodes, n_switches = int(hdr[0]), int(hdr[3])
    n_hosts = n_nodes - n_switches
    switch_ids = set(map(int, lines[1].split()))
    links = []
    adj = {}
    for l in lines[2:]:
        p = l.split()
        a, b = int(p[0]), int(p[1])
        links.append((a, b, p[2], p[3], float(p[4])))
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    # BFS tiering from hosts (matches SetupActiveMeasurement in common.h):
    # tier 1 = ToR/Leaf, tier 2 = Spine (2-tier) or Agg (3-tier), tier 3 = Core (3-tier).
    host_ids = set(range(n_nodes)) - switch_ids
    dist = {h: 0 for h in host_ids}
    q = deque(host_ids)
    while q:
        cur = q.popleft()
        for nb in adj.get(cur, ()):
            if nb in switch_ids and nb not in dist:
                dist[nb] = dist[cur] + 1
                q.append(nb)
    tiers = {}
    for sw in switch_ids:
        if sw in dist:
            tiers.setdefault(dist[sw], set()).add(sw)
    max_tier = max(tiers.keys()) if tiers else 0

    # Pick a Tier-1 <-> Tier-2 link (ToR<->Spine in 2-tier, ToR<->Agg in 3-tier),
    # falling back to any inter-switch link for flat topologies.
    t1, t2 = tiers.get(1, set()), tiers.get(2, set())
    fabric_link = None
    for a, b, *_ in links:
        if (a in t1 and b in t2) or (b in t1 and a in t2):
            fabric_link = (a, b)
            break
    if fabric_link is None:
        for a, b, *_ in links:
            if a in switch_ids and b in switch_ids:
                fabric_link = (a, b)
                break
    return n_hosts, n_switches, max_tier, tiers, fabric_link


def generate_leaf_spine_topo(path: Path, leaves: int, spines: int, hosts_per_leaf: int):
    n_hosts = leaves * hosts_per_leaf
    leaf0, spine0 = n_hosts, n_hosts + leaves
    links = []
    for h in range(n_hosts):
        links.append((h, leaf0 + h // hosts_per_leaf, '100Gbps', '0.001ms', 0.0))
    for l in range(leaves):
        for s in range(spines):
            links.append((leaf0 + l, spine0 + s, '100Gbps', '0.001ms', 0.0))
    with open(path, 'w') as f:
        f.write(f"{n_hosts + leaves + spines} 1 0 {leaves + spines} {len(links)} A100\n")
        f.write(' '.join(map(str, range(leaf0, spine0 + spines))) + '\n')
        for a, b, bw, lat, err in links:
            f.write(f"{a} {b} {bw} {lat} {err}\n")


def generate_fattree_topo(path: Path, k: int):
    if k < 2 or k % 2 != 0:
        raise ValueError(f"Fat-Tree k must be an even integer >= 2, got {k}")
    half = k // 2
    n_hosts = k * half * half
    n_tor = k * half
    n_agg = k * half
    n_core = half * half
    tor0 = n_hosts
    agg0 = tor0 + n_tor
    core0 = agg0 + n_agg
    n_switches = n_tor + n_agg + n_core
    links = []
    for h in range(n_hosts):
        links.append((h, tor0 + h // half, '100Gbps', '0.001ms', 0.0))
    for p in range(k):
        for t in range(half):
            for a in range(half):
                links.append((tor0 + p * half + t, agg0 + p * half + a, '100Gbps', '0.001ms', 0.0))
        for a in range(half):
            for c in range(half):
                links.append((agg0 + p * half + a, core0 + a * half + c, '100Gbps', '0.001ms', 0.0))
    with open(path, 'w') as f:
        f.write(f"{n_hosts + n_switches} 1 0 {n_switches} {len(links)} A100\n")
        f.write(' '.join(map(str, range(tor0, tor0 + n_switches))) + '\n')
        for a, b, bw, lat, err in links:
            f.write(f"{a} {b} {bw} {lat} {err}\n")


def write_injected_topo(src_topo: Path, dst_topo: Path, loss_link, loss_rate: float):
    lines = [l.strip() for l in src_topo.read_text().splitlines() if l.strip()]
    out = [lines[0], lines[1]]
    target = set(loss_link)
    for l in lines[2:]:
        p = l.split()
        a, b = int(p[0]), int(p[1])
        err = loss_rate if {a, b} == target else float(p[4])
        out.append(f"{a} {b} {p[2]} {p[3]} {err}")
    dst_topo.write_text('\n'.join(out) + '\n')


def write_workload(path: Path, n_hosts: int, tp: int, msg_mb: int, layers: int = 2):
    size = msg_mb * 1024 * 1024
    path.write_text(
        f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {tp} ep: 1 pp: 1 vpp: 1 ga: 1 "
        f"all_gpus: {n_hosts} checkpoints: 0 checkpoint_initiates: 0\n{layers}\n"
        + ''.join(f"layer{i} -1 1000 ALLREDUCE {size} 1000 NONE 0 1000 ALLREDUCE {size} 1\n"
                  for i in range(layers))
    )


def infer_effective_k(out_lines):
    """Infer effective per-flow upstream fan-in k from SS_FLOW rows (announced / expected)."""
    ks = []
    for r in out_lines[1:]:
        if not r.startswith('SS_FLOW,'):
            continue
        f = r.split(',', 11)
        if len(f) < 12 or f[10] != 'MEASURED':
            continue
        detail = f[11]
        # detail format: "flow=... announced=N counted=M u1>d:c1/e1;u2>d:c2/e2;..."
        parts = [tok for tok in detail.split() if '>' in tok and '/' in tok]
        if parts:
            n_up = len([seg for seg in parts[0].split(';') if seg])
            if n_up > 0:
                ks.append(n_up)
    return max(1, round(statistics.median(ks))) if ks else 1


def run_sim(binary: Path, folder: Path, topo_src: Path, workload_src: Path,
            extra_conf: str, threads: int, timeout: int):
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(topo_src, folder / 'topo.txt')
    shutil.copy2(workload_src, folder / 'workload.txt')
    conf = (COMMON / 'network.conf.in').read_text().replace('@ENABLE_MONITOR@', '0').replace('@BUFFER_MB@', '32')
    conf += (
        "\nHAS_WIN 1\nENABLE_SOURCE_ROUTING 1\nSR_SPRAY_MODE JSQ2\n"
        "RETRANSMISSION_MODE SELECTIVE_REPEAT\nACTIVE_MEASUREMENT SPRAYSENSE\n"
        f"MEAS_START 0\nMEAS_PERIOD 0\n{extra_conf}"
    )
    (folder / 'network.conf').write_text(conf)
    (folder / 'system.txt').write_text((COMMON / 'system.txt').read_text())
    (folder / 'trace.txt').write_text('0\n')
    (folder / 'flow.txt').write_text('0\n')
    env = dict(os.environ, AS_NVLS_ENABLE='0', AS_PXN_ENABLE='0', AS_SEND_LAT='0')
    with open(folder / 'run.log', 'w') as log:
        res = subprocess.run(
            [str(binary.resolve()), '-t', str(threads), '-w', 'workload.txt', '-n', 'topo.txt',
             '-c', 'network.conf', '-s', 'system.txt', '-r', 'run'],
            cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
        )
    log_txt = (folder / 'run.log').read_text(errors='replace')
    if res.returncode != 0 or 'all passes finished at time:' not in log_txt:
        raise RuntimeError(f"Simulation in {folder} failed (rc={res.returncode}); see {folder / 'run.log'}")
    out_lines = (folder / 'run.meas.csv').read_text().splitlines()
    rep_lines = (folder / 'run.meas_report.csv').read_text().splitlines()
    return log_txt, out_lines, rep_lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--binary', type=Path, default=ROOT / 'bin/SimAI_simulator')
    ap.add_argument('--topo', type=Path, default=None, help='Path to topo.txt (2-tier, 3-tier, or custom)')
    ap.add_argument('--fattree-k', type=int, default=None,
                    help='Generate a 3-tier k-ary Fat-Tree (e.g. 4 for 16 hosts, 8 ToR, 8 Agg, 4 Core)')
    ap.add_argument('--leaves', type=int, default=4, help='Leaves for generated 2-tier Leaf-Spine')
    ap.add_argument('--spines', type=int, default=4, help='Spines for generated 2-tier Leaf-Spine')
    ap.add_argument('--hosts-per-leaf', type=int, default=1, help='Hosts per leaf for generated Leaf-Spine')
    ap.add_argument('--workload', type=Path, default=None, help='Optional custom workload.txt')
    ap.add_argument('--tp', type=int, default=None, help='TP group size for generated Ring-AllReduce workload')
    ap.add_argument('--msg-mb', type=int, default=32, help='Message size (MiB) for clean baseline run')
    ap.add_argument('--loss-rates', default='0.05,0.02,0.015,0.01,0.005',
                    help='Comma-separated target cable loss rates to tabulate')
    ap.add_argument('--margin', type=float, default=1.25, help='Safety multiplier on worst healthy |z_min|')
    ap.add_argument('--payload-bytes', type=int, default=1000, help='PACKET_PAYLOAD_SIZE in bytes')
    ap.add_argument('--verify-loss', type=float, default=None,
                    help='Optional loss rate to inject on a Tier-1<->Tier-2 fabric link to verify calibration')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--output', type=Path, default=Path('/tmp/ss-jsq2-calibration'))
    args = ap.parse_args()

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    topo_path = args.topo
    if topo_path is None:
        topo_path = args.output / 'generated_topo.txt'
        if args.fattree_k is not None:
            generate_fattree_topo(topo_path, args.fattree_k)
        else:
            generate_leaf_spine_topo(topo_path, args.leaves, args.spines, args.hosts_per_leaf)

    n_hosts, n_switches, max_tier, tiers, fabric_link = parse_topo(topo_path)
    tp = args.tp if args.tp is not None else (args.fattree_k if args.fattree_k is not None else 2)
    workload_path = args.workload
    if workload_path is None:
        workload_path = args.output / 'generated_workload.txt'
        write_workload(workload_path, n_hosts, tp, args.msg_mb)

    tier_summary = ', '.join(f"T{t}={len(s)}" for t, s in sorted(tiers.items()))
    print(f"Calibrating SpraySense JSQ2 on {max_tier}-tier topology "
          f"({n_hosts} hosts, {n_switches} switches: {tier_summary})...")
    clean_dir = args.output / 'clean'
    _, out_lines, _ = run_sim(
        args.binary, clean_dir, topo_path, workload_path,
        extra_conf='SS_SENSITIVITY 4.0\nSS_MIN_PKTS_PER_PATH 1000\n',
        threads=args.threads, timeout=args.timeout
    )

    zs = [float(r.split(',')[9]) for r in out_lines[1:] if r.startswith('SS_TEST,')]
    if not zs:
        sys.exit('ERROR: No SS_TEST rows produced in clean run; increase --msg-mb.')

    k_paths = infer_effective_k(out_lines)
    z_min = min(zs)
    z_std = statistics.pstdev(zs) if len(zs) > 1 else 1.0
    # Recommended sensitivity: safely above both empirical worst |z_min| and 4*c, capped at Binomial 4.0
    s_rec = min(4.0, max(0.5, round(max(args.margin * abs(z_min), 4.0 * z_std), 2)))

    print(f"\nClean baseline results ({len(zs)} SS_TEST samples, effective upstream fan-in k={k_paths}):")
    print(f"  worst healthy z_min  = {z_min:.3f}")
    print(f"  empirical std(z) (c) = {z_std:.3f}  (1.0 = RANDOM, <1.0 = JSQ2 variance reduction)")
    print(f"  recommended SS_SENSITIVITY = {s_rec:.2f}")
    if z_std >= 0.85:
        print("  NOTE: Fabric queues were mostly empty (c ~ 1.0), so JSQ2 behaved near RANDOM.")
    if k_paths <= 2:
        print("  NOTE: Effective upstream fan-in k <= 2 (e.g. Fat-Tree k=4 has only 2 uplinks/ToR); "
              "retransmission inflation can mask losses against announced/k (Paper §5.4 / App. A). "
              "Use >= 4 uplinks/ToR (e.g. --spines 4 or --fattree-k 8) for reliable localization.")

    rates = [float(x) for x in args.loss_rates.split(',') if x.strip()]
    retx_factor = (k_paths - 1.0) / k_paths if k_paths > 1 else 1.0
    print(f"\nRecommended SS_MIN_PKTS_PER_PATH & flow size (k={k_paths}, payload={args.payload_bytes} B, "
          f"retx-adjusted p_eff=p*{retx_factor:.2f}):")
    print(f"  {'Loss p':>8} | {'Pmin (min)':>11} | {'Pmin (reliable)':>15} | {'Flow Size (MB)':>14}")
    print(f"  {'-'*8}-+-{'-'*11}-+-{'-'*15}-+-{'-'*14}")
    pmin_by_rate = {}
    for p in rates:
        p_eff = p * retx_factor
        pmin_min = math.ceil((s_rec / p_eff) ** 2)
        pmin_rel = math.ceil(((s_rec + 2.0 * max(z_std, 0.25)) / p_eff) ** 2)
        flow_mb = k_paths * pmin_rel * args.payload_bytes / 1e6
        pmin_by_rate[p] = pmin_rel
        print(f"  {p*100:7.2f}% | {pmin_min:11d} | {pmin_rel:15d} | {flow_mb:13.2f}M")

    sample_p = rates[0]
    print("\nSuggested network.conf snippet (for " + f"{sample_p*100:.2f}% loss):")
    print("  ENABLE_SOURCE_ROUTING 1")
    print("  SR_SPRAY_MODE JSQ2")
    print("  RETRANSMISSION_MODE SELECTIVE_REPEAT")
    print("  ACTIVE_MEASUREMENT SPRAYSENSE")
    print(f"  SS_SENSITIVITY {s_rec:.2f}")
    print(f"  SS_MIN_PKTS_PER_PATH {pmin_by_rate[sample_p]}")

    if args.verify_loss is not None:
        if fabric_link is None:
            sys.exit('ERROR: Could not identify a fabric link for --verify-loss.')
        p = args.verify_loss
        p_eff = p * retx_factor
        pmin_ver = math.ceil(((s_rec + 2.0 * max(z_std, 0.25)) / p_eff) ** 2)
        need_mb = max(args.msg_mb, math.ceil(k_paths * pmin_ver * args.payload_bytes / (1024 * 1024)) + 4)
        ver_topo = args.output / 'verify_topo.txt'
        ver_wl = args.output / 'verify_workload.txt'
        write_injected_topo(topo_path, ver_topo, fabric_link, p)
        if args.workload is None:
            write_workload(ver_wl, n_hosts, tp, need_mb)
        else:
            shutil.copy2(args.workload, ver_wl)
        print(f"\nVerifying calibrated (s={s_rec:.2f}, Pmin={pmin_ver}) with {p*100:.2f}% loss on link {fabric_link}...")
        _, _, rep_lines = run_sim(
            args.binary, args.output / 'verify', ver_topo, ver_wl,
            extra_conf=f"RTO 1\nSS_SENSITIVITY {s_rec:.2f}\nSS_MIN_PKTS_PER_PATH {pmin_ver}\n",
            threads=args.threads, timeout=args.timeout
        )
        localized = set()
        for r in rep_lines[1:]:
            f = r.split(',', 5)
            if len(f) >= 6 and f[2] == 'LINK_LOCALIZED':
                localized.add((int(f[3]), int(f[4])))
        exp_dir = {(fabric_link[0], fabric_link[1]), (fabric_link[1], fabric_link[0])}
        wrong = localized - exp_dir
        if wrong:
            sys.exit(f"FAIL: wrong links localized: {wrong}")
        if not (localized & exp_dir):
            sys.exit(f"FAIL: faulty link {fabric_link} was not localized (got {localized})")
        print(f"PASS verification: localized={sorted(localized)} (0 false positives)")


if __name__ == '__main__':
    main()
