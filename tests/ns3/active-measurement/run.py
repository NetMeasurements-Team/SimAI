#!/usr/bin/env python3
"""Active-measurement regression and multi-topology test harness (OmniPath Ping over SRv6).

Covers the paper topologies and OPP features:
  - Leaf-Spine (2-tier Clos: stateful leaves, stateless spines)
      clean-opp, loss-opp, clean-opp-sr, loss-opp-sr,
      ls-loss-access, ls-congestion, ls-opp-pairs,
      ls-opp-pairs-no-qp, ls-opp-pairs-bad-host, ls-mtp-loss
  - 3-tier Fat-Tree k=4 (stateful ToR + Agg, stateless Core)
      ft4-clean, ft4-loss-tor-agg, ft4-loss-agg-core
  - 2D Torus 4x4 (all switches stateful)
      torus2d-clean, torus2d-loss
  - 3D Torus 2x2x2 (all switches stateful)
      torus3d-clean, torus3d-loss

Stdlib only.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / 'tests/ns3/common'


def build_leaf_spine(leaves=4, spines=4, hosts_per_leaf=1, loss_link=None, loss_rate=0.05, slow_links=None):
    n_hosts = leaves * hosts_per_leaf
    leaf0, spine0 = n_hosts, n_hosts + leaves
    switch_ids = list(range(leaf0, spine0 + spines))
    links = []
    for h in range(n_hosts):
        l = leaf0 + (h // hosts_per_leaf)
        err = loss_rate if loss_link and {h, l} == set(loss_link) else 0.0
        bw = '25Gbps' if slow_links and ((h, l) in slow_links or (l, h) in slow_links) else '100Gbps'
        links.append((h, l, bw, '0.001ms', err))
    for l in range(leaves):
        for s in range(spines):
            a, b = leaf0 + l, spine0 + s
            err = loss_rate if loss_link and {a, b} == set(loss_link) else 0.0
            bw = '25Gbps' if slow_links and ((a, b) in slow_links or (b, a) in slow_links) else '100Gbps'
            links.append((a, b, bw, '0.001ms', err))
    return n_hosts, switch_ids, links


def build_leaf_spine_slow_spine():
    # healthy 4x4 Leaf-Spine; every link of spine 11 has 5 us instead of 1 us of delay
    n_hosts, switch_ids, links = build_leaf_spine(4, 4, 1)
    return n_hosts, switch_ids, [(a, b, bw, '0.005ms' if b == 11 else lat, err) for a, b, bw, lat, err in links]


def build_dual_tor(loss_link=None):
    # every host has two NICs, on two leaves of the same plane (AlibabaHPN / DCN+ dual ToR)
    links = [(h, l, '100Gbps', '0.001ms', 0.0) for h in range(4) for l in ((4, 5) if h < 2 else (6, 7))]
    links += [(l, s, '100Gbps', '0.001ms', 0.05 if (l, s) == loss_link else 0.0)
              for l in range(4, 8) for s in (8, 9)]
    return 4, list(range(4, 10)), links


def build_leaf_spine_missing_link():
    # SpraySense Fig. 3: link 10-13 is a known failure (absent), and flows from the same
    # source leaf go to leaf 10 (3 spines) and to another leaf (4 spines) at the same time
    leaf_of = [8, 8, 9, 10, 10, 9, 11, 11]
    links = [(h, l, '100Gbps', '0.001ms', 0.0) for h, l in enumerate(leaf_of)]
    links += [(l, s, '100Gbps', '0.001ms', 0.0)
              for l in range(8, 12) for s in range(12, 16) if (l, s) != (10, 13)]
    return 8, list(range(8, 16)), links


def build_fattree_k4(loss_link=None, loss_rate=0.05):
    # k=4 Fat-Tree: 16 hosts (0..15), 8 ToR (16..23), 8 Agg (24..31), 4 Core (32..35)
    n_hosts = 16
    tor0, agg0, core0 = 16, 24, 32
    switch_ids = list(range(16, 36))
    links = []

    def add(a, b):
        err = loss_rate if loss_link and {a, b} == set(loss_link) else 0.0
        links.append((a, b, '100Gbps', '0.001ms', err))

    for h in range(n_hosts):
        add(h, tor0 + h // 2)
    for p in range(4):
        for t in range(2):
            for a in range(2):
                add(tor0 + 2 * p + t, agg0 + 2 * p + a)
        for a in range(2):
            for c in range(2):
                add(agg0 + 2 * p + a, core0 + 2 * a + c)
    return n_hosts, switch_ids, links


def build_torus_2d(rows=4, cols=4, loss_link=None, loss_rate=0.05):
    # rows*cols hosts (0..N-1), switches (N..2N-1)
    n = rows * cols
    switch_ids = list(range(n, 2 * n))
    links, seen = [], set()

    def add(a, b):
        key = (min(a, b), max(a, b))
        if key in seen or a == b:
            return
        seen.add(key)
        err = loss_rate if loss_link and {a, b} == set(loss_link) else 0.0
        links.append((a, b, '100Gbps', '0.001ms', err))

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            sw = n + idx
            add(idx, sw)
            add(sw, n + ((r + 1) % rows) * cols + c)
            add(sw, n + r * cols + ((c + 1) % cols))
    return n, switch_ids, links


def build_torus_3d(dx=2, dy=2, dz=2, loss_link=None, loss_rate=0.05):
    n = dx * dy * dz
    switch_ids = list(range(n, 2 * n))
    links, seen = [], set()

    def nid(x, y, z):
        return (x * dy + y) * dz + z

    def add(a, b):
        key = (min(a, b), max(a, b))
        if key in seen or a == b:
            return
        seen.add(key)
        err = loss_rate if loss_link and {a, b} == set(loss_link) else 0.0
        links.append((a, b, '100Gbps', '0.001ms', err))

    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                i = nid(x, y, z)
                sw = n + i
                add(i, sw)
                add(sw, n + nid((x + 1) % dx, y, z))
                add(sw, n + nid(x, (y + 1) % dy, z))
                add(sw, n + nid(x, y, (z + 1) % dz))
    return n, switch_ids, links


def write_case(folder, topo, tp_size, extra_conf, msg_mb=16, measurement='OPP'):
    n_hosts, switch_ids, links = topo
    folder.mkdir(parents=True)
    with open(folder / 'topo.txt', 'w') as f:
        f.write(f"{n_hosts + len(switch_ids)} 1 0 {len(switch_ids)} {len(links)} A100\n")
        f.write(' '.join(map(str, switch_ids)) + '\n')
        for a, b, bw, lat, err in links:
            f.write(f"{a} {b} {bw} {lat} {err}\n")
    size = msg_mb * 1024 * 1024
    (folder / 'workload.txt').write_text(
        f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {tp_size} ep: 1 pp: 1 vpp: 1 ga: 1 "
        f"all_gpus: {n_hosts} checkpoints: 0 checkpoint_initiates: 0\n2\n"
        + ''.join(f"layer{i} -1 1000 ALLREDUCE {size} 1000 NONE 0 1000 ALLREDUCE {size} 1\n" for i in range(2))
    )
    conf = (COMMON / 'network.conf.in').read_text().replace('@ENABLE_MONITOR@', '0').replace('@BUFFER_MB@', '32')
    conf += f"\nHAS_WIN 1\nENABLE_SOURCE_ROUTING 1\nACTIVE_MEASUREMENT {measurement}\nMEAS_START 0\n{extra_conf}"
    (folder / 'network.conf').write_text(conf)
    (folder / 'system.txt').write_text((COMMON / 'system.txt').read_text())
    (folder / 'trace.txt').write_text('0\n')
    (folder / 'flow.txt').write_text('0\n')


BASE_CLEAN = 'MEAS_PERIOD 500\nOPP_T_EXPIRE 1000\nOPP_T_QDELAY 100000\n'
BASE_LOSS = 'RTO 1\nMEAS_PERIOD 500\nOPP_T_EXPIRE 1000\nOPP_T_QDELAY 100000\n'


def make_cases():
    slow_uplinks = {(8, 12), (8, 13)}
    return {
        # --- Original 4-host Leaf-Spine regression cases ---
        'clean-opp': dict(
            group='leaf-spine',
            topo=lambda: build_leaf_spine(4, 4, 1),
            tp=2, msg_mb=64, extra=BASE_CLEAN,
            stateful=4, stateless=4,
        ),
        'loss-opp': dict(
            group='leaf-spine',
            topo=lambda: build_leaf_spine(4, 4, 1, loss_link=(5, 9)),
            tp=2, msg_mb=64, extra=BASE_LOSS,
            stateful=4, stateless=4, expected_loss=(5, 9), expect_logical=True,
        ),
        'clean-opp-sr': dict(
            group='leaf-spine',
            topo=lambda: build_leaf_spine(4, 4, 1),
            tp=2, msg_mb=64, extra='RETRANSMISSION_MODE SELECTIVE_REPEAT\n' + BASE_CLEAN,
            stateful=4, stateless=4,
        ),
        'loss-opp-sr': dict(
            group='leaf-spine',
            topo=lambda: build_leaf_spine(4, 4, 1, loss_link=(5, 9)),
            tp=2, msg_mb=64, extra='RETRANSMISSION_MODE SELECTIVE_REPEAT\n' + BASE_LOSS,
            stateful=4, stateless=4, expected_loss=(5, 9), expect_logical=True,
        ),
        # --- Leaf-Spine (8 hosts, 2 hosts/leaf): access loss, congestion, OPP_PAIRS, MTP ---
        'ls-loss-access': dict(
            group='leaf-spine',
            topo=lambda: build_leaf_spine(4, 4, 2, loss_link=(0, 8)),
            tp=2, msg_mb=16, extra=BASE_LOSS,
            stateful=4, stateless=4, expected_loss=(0, 8), expect_logical=False,
        ),
        # Two leaves of the destination are behind the same uplink: the right one must be blamed.
        'ls-loss-dual-tor': dict(
            group='leaf-spine',
            topo=lambda: build_dual_tor(loss_link=(4, 8)),
            tp=2, msg_mb=32, extra='RETRANSMISSION_MODE SELECTIVE_REPEAT\n' + BASE_LOSS,
            stateful=4, stateless=2, expected_loss=(4, 8), expect_logical=True,
        ),
        'ls-congestion': dict(
            group='features',
            topo=lambda: build_leaf_spine(4, 2, 2, slow_links=slow_uplinks),
            tp=2, msg_mb=8, extra='MEAS_PERIOD 500\nOPP_T_EXPIRE 2000\nOPP_T_QDELAY 1\n',
            stateful=4, stateless=2, expect_cong=True, expect_cong_uplinks=slow_uplinks,
        ),
        'ls-opp-pairs': dict(
            group='features',
            topo=lambda: build_leaf_spine(4, 4, 2),
            tp=2, msg_mb=8, extra=BASE_CLEAN + 'OPP_PAIRS [(0,1),(0,2)]\n'
            '# OPP_PAIRS [(0,4)]\nHAS_WIN 1  // OPP_PAIRS [(0,6)]\n',  # comments are ignored
            stateful=4, stateless=4, expect_pairs={(0, 1): {1}, (0, 2): {4}},
        ),
        'ls-opp-pairs-no-qp': dict(
            group='features',
            topo=lambda: build_leaf_spine(4, 4, 2),
            tp=2, msg_mb=4, extra=BASE_CLEAN + 'OPP_PAIRS [(0,1),(0,7)]\n',
            expect_abort='OPP_PAIRS (0, 7) has no matching QP',
        ),
        'ls-opp-pairs-bad-host': dict(
            group='features',
            topo=lambda: build_leaf_spine(4, 4, 2),
            tp=2, msg_mb=4, extra=BASE_CLEAN + 'OPP_PAIRS [(0,8)]\n',
            expect_abort='is not a valid host',
        ),
        'ls-mtp-loss': dict(
            group='features',
            topo=lambda: build_leaf_spine(4, 4, 2, loss_link=(9, 13)),
            tp=2, msg_mb=8, threads=2, extra=BASE_LOSS,
            stateful=4, stateless=4, expected_loss=(9, 13), expect_logical=True,
        ),
        # --- 3-tier Fat-Tree k=4 (16 hosts, 8 ToR, 8 Agg, 4 Core) ---
        'ft4-clean': dict(
            group='fattree',
            topo=lambda: build_fattree_k4(),
            tp=4, msg_mb=8, extra=BASE_CLEAN,
            stateful=16, stateless=4,
        ),
        'ft4-loss-tor-agg': dict(
            group='fattree',
            topo=lambda: build_fattree_k4(loss_link=(16, 24)),
            tp=4, msg_mb=8, extra=BASE_LOSS,
            stateful=16, stateless=4, expected_loss=(16, 24), expect_logical=False,
        ),
        'ft4-loss-agg-core': dict(
            group='fattree',
            topo=lambda: build_fattree_k4(loss_link=(24, 32)),
            tp=4, msg_mb=8, extra=BASE_LOSS,
            stateful=16, stateless=4, expected_loss=(24, 32), expect_logical=True,
        ),
        # --- 2D Torus 4x4 (16 hosts, 16 stateful switches) ---
        'torus2d-clean': dict(
            group='torus2d',
            topo=lambda: build_torus_2d(4, 4),
            tp=4, msg_mb=8, extra=BASE_CLEAN,
            stateful=16, stateless=0,
        ),
        'torus2d-loss': dict(
            group='torus2d',
            topo=lambda: build_torus_2d(4, 4, loss_link=(16, 17)),
            tp=4, msg_mb=8, extra=BASE_LOSS,
            stateful=16, stateless=0, expected_loss=(16, 17), expect_logical=False,
        ),
        # --- 3D Torus 2x2x2 (8 hosts, 8 stateful switches) ---
        'torus3d-clean': dict(
            group='torus3d',
            topo=lambda: build_torus_3d(2, 2, 2),
            tp=2, msg_mb=8, extra=BASE_CLEAN,
            stateful=8, stateless=0,
        ),
        'torus3d-loss': dict(
            group='torus3d',
            topo=lambda: build_torus_3d(2, 2, 2, loss_link=(8, 9)),
            tp=2, msg_mb=8, extra=BASE_LOSS,
            stateful=8, stateless=0, expected_loss=(8, 9), expect_logical=False,
        ),
        # --- SpraySense across SR_SPRAY_MODE: RANDOM, JSQ2, EQUAL_SPLIT ---
        'ss-clean-random': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 1),
            tp=2, msg_mb=64,
            extra='SR_SPRAY_MODE RANDOM\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
        ),
        'ss-loss-random': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 1, loss_link=(5, 9), loss_rate=0.08),
            tp=2, msg_mb=64,
            extra='SR_SPRAY_MODE RANDOM\nRTO 1\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
            expected_loss=(5, 9), must_detect=True,
        ),
        'ss-clean-jsq2': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 1),
            tp=2, msg_mb=64,
            extra='SR_SPRAY_MODE JSQ2\nSS_SENSITIVITY 1.2\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
        ),
        'ss-loss-jsq2': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 1, loss_link=(5, 9)),
            tp=2, msg_mb=64,
            extra='SR_SPRAY_MODE JSQ2\nSS_SENSITIVITY 1.2\nRTO 1\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
            expected_loss=(5, 9), must_detect=True,
        ),
        'ss-clean-equal-split': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 1),
            tp=2, msg_mb=32,
            extra='SR_SPRAY_MODE EQUAL_SPLIT\nSS_SENSITIVITY 1.0\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
            check_zero_var=True,
        ),
        'ss-loss-equal-split': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 1, loss_link=(5, 9)),
            tp=2, msg_mb=32,
            extra='SR_SPRAY_MODE EQUAL_SPLIT\nSS_SENSITIVITY 1.0\nRTO 1\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
            expected_loss=(5, 9), must_detect=True,
        ),
        'ss-slow-spine-jsq2': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=build_leaf_spine_slow_spine,
            tp=2, msg_mb=64,
            extra='SR_SPRAY_MODE JSQ2\nSS_SENSITIVITY 1.2\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
        ),
        'ss-slow-spine-equal-split': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=build_leaf_spine_slow_spine,
            tp=2, msg_mb=32,
            extra='SR_SPRAY_MODE EQUAL_SPLIT\nSS_SENSITIVITY 1.0\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
        ),
        'ss-missing-link-jsq2': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=build_leaf_spine_missing_link,
            tp=2, msg_mb=64,
            extra='SR_SPRAY_MODE JSQ2\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
        ),
        'ss-missing-link-jsq2-noprio': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=build_leaf_spine_missing_link,
            tp=2, msg_mb=64,
            extra='SR_SPRAY_MODE JSQ2\nSS_PRIORITIZE 0\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
            expect_false_positives=True,
        ),
        # One ring: each leaf only talks to its two neighbours (Paper Fig. 5, §5.5)
        'ss-ring-localize': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 1, loss_link=(5, 9)),
            tp=4, msg_mb=48,
            extra='SR_SPRAY_MODE JSQ2\nSS_SENSITIVITY 1.2\nRTO 1\nRETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 8000\n',
            expected_loss=(5, 9), must_detect=True,
        ),
        # Spine 12 -> leaf 9 is 4x slower: without a send window its queue grows until
        # spine 12 pauses the source leaves.
        'ss-pfc-discard': dict(
            group='spraysense', measurement='SPRAYSENSE',
            topo=lambda: build_leaf_spine(4, 4, 2, slow_links={(9, 12)}),
            tp=2, msg_mb=16,
            extra='SR_SPRAY_MODE RANDOM\nHAS_WIN 0\nBUFFER_SIZE 8\n'
                  'RETRANSMISSION_MODE SELECTIVE_REPEAT\nMEAS_PERIOD 0\nSS_MIN_PKTS_PER_PATH 1000\n',
            expect_pfc_discard=True,
        ),
    }


def check_pfc_discard(folder, out, rep):
    # run.pfc.txt: time, node, node type, port, 1 = pause / 0 = resume, logged where the frame arrives.
    # Hosts are wired first, so ports 1..2 of a leaf face hosts and the others face spines.
    paused = {}
    for l in (folder / 'run.pfc.txt').read_text().splitlines():
        t, node, _, port, typ = map(int, l.split()[:5])
        if typ == 1 and 8 <= node < 12 and port > 2:
            paused.setdefault(node, t)
    if not paused:
        raise ValueError('no PFC pause reached a source-leaf uplink')
    selected = {r.split('flow=')[1] for r in rep[1:] if ',SELECT,' in r}
    discarded, measured = {}, set()
    for r in out[1:]:
        f = r.split(',', 11)
        if f[0] != 'SS_FLOW':
            continue
        flow = f[11].split('flow=')[1].split()[0]
        if f[10] == 'MEASURED':
            measured.add(flow)
        elif flow in discarded:
            raise ValueError(f'flow {flow} discarded more than once')
        else:
            discarded[flow] = (int(f[2]), int(f[1]))
    if not discarded or not measured:
        raise ValueError(f'expected discarded and measured flows, got {len(discarded)} and {len(measured)}')
    if measured & discarded.keys():
        raise ValueError(f'discarded flows were still measured: {measured & discarded.keys()}')
    if selected != measured | discarded.keys():
        raise ValueError(f'selected flows neither measured nor discarded: {selected - measured - discarded.keys()}')
    for flow, (leaf, t) in discarded.items():
        if leaf not in paused or t < paused[leaf]:
            raise ValueError(f'flow {flow} discarded at leaf {leaf} without a PFC pause')
    n_tests = sum(r.startswith('SS_TEST,') for r in out[1:])
    if n_tests != 4 * len(measured):
        raise ValueError(f'{n_tests} tests for {len(measured)} measured flows on 4 spines')
    return dict(discarded=sorted(discarded), measured=len(measured), ss_tests=n_tests)


def check(folder, rc, spec):
    log = (folder / 'run.log').read_text(errors='replace')
    if 'expect_abort' in spec:
        if rc == 0:
            raise ValueError('expected non-zero exit (abort), got 0')
        if spec['expect_abort'] not in log:
            raise ValueError(f"expected abort message {spec['expect_abort']!r} not found in log")
        return dict(aborted_as_expected=True, rc=rc)

    if rc != 0:
        raise ValueError(f'simulator exited with code {rc}')
    if 'all passes finished at time:' not in log:
        raise ValueError('workload did not finish')
    if 'active measurement:' not in log:
        raise ValueError('active measurement was not set up')

    rep = (folder / 'run.meas_report.csv').read_text().splitlines()
    out = (folder / 'run.meas.csv').read_text().splitlines()

    if spec.get('measurement', 'OPP') == 'SPRAYSENSE':
        ss_tests = [r.split(',') for r in out[1:] if r.startswith('SS_TEST,')]
        path_fails, localized = [], set()
        for r in rep[1:]:
            f = r.split(',', 5)
            if len(f) < 6:
                continue
            if f[2] == 'PATH_FAILURE':
                path_fails.append((int(f[3]), int(f[4]), f[5]))
            elif f[2] == 'LINK_LOCALIZED':
                localized.add((int(f[3]), int(f[4])))
        if not ss_tests:
            raise ValueError('no SS_TEST rows recorded')
        exp_loss = spec.get('expected_loss')
        if spec.get('expect_false_positives'):
            if not path_fails:
                raise ValueError('expected path failures without prioritization, got none')
        elif exp_loss is None:
            if path_fails or localized:
                raise ValueError(f'false positives: path_fails={len(path_fails)} localized={localized}')
            if spec.get('check_zero_var'):
                max_diff = max(abs(float(t[6]) - float(t[7])) for t in ss_tests)
                if max_diff > 2.0:
                    raise ValueError(f'EQUAL_SPLIT expected ~0 variance, got max |cnt-exp|={max_diff}')
        else:
            exp_dir = {(exp_loss[0], exp_loss[1]), (exp_loss[1], exp_loss[0])}
            wrong = {l for l in localized if l not in exp_dir}
            if wrong:
                raise ValueError(f'wrong localized links: {wrong}')
            if spec.get('must_detect') and not (localized & exp_dir):
                raise ValueError(f'lossy link {exp_loss} was not localized (path_fails={len(path_fails)} localized={localized})')
        if spec.get('expect_pfc_discard'):
            return check_pfc_discard(folder, out, rep)
        return dict(ss_tests=len(ss_tests), path_failures=len(path_fails), localized=sorted(localized))

    m = re.search(r'OP cache on (\d+) switches, (\d+) stateless top-tier switches', log)
    if not m:
        raise ValueError('missing OP cache placement log')
    st, sl = int(m.group(1)), int(m.group(2))
    if spec.get('stateful') is not None and st != spec['stateful']:
        raise ValueError(f"stateful switches={st}, expected {spec['stateful']}")
    if spec.get('stateless') is not None and sl != spec['stateless']:
        raise ValueError(f"stateless switches={sl}, expected {spec['stateless']}")

    phys_loss, log_loss, cong_links = set(), set(), set()
    failures = 0
    for r in rep[1:]:
        f = r.split(',', 5)
        if len(f) < 6:
            continue
        ev = f[2]
        if ev == 'PACKET_LOSS':
            phys_loss.add((int(f[3]), int(f[4])))
            failures += 1
        elif ev == 'PACKET_LOSS_LOGICAL_LINK':
            nxt = int(f[5].split()[0].split('=')[1])
            log_loss.add((int(f[3]), int(f[4]), nxt))
            failures += 1
        elif ev == 'CONGESTION':
            cong_links.add((int(f[3]), int(f[4])))
        elif ev in ('FORWARDING_LOOP', 'MISCONFIGURED_SWITCH'):
            failures += 1

    exp_loss = spec.get('expected_loss')
    if exp_loss is None:
        if phys_loss or log_loss or failures:
            raise ValueError(f'false positives: phys={phys_loss} log={log_loss} failures={failures}')
    else:
        exp_dir = {(exp_loss[0], exp_loss[1]), (exp_loss[1], exp_loss[0])}
        if spec.get('expect_logical'):
            if not log_loss:
                raise ValueError(f'expected PACKET_LOSS_LOGICAL_LINK, got none (phys={phys_loss})')
            wrong_log = {e for e in log_loss if not ({(e[0], e[1]), (e[1], e[2])} & exp_dir)}
            wrong_phys = {e for e in phys_loss if e not in exp_dir}
            if wrong_log or wrong_phys:
                raise ValueError(f'wrong detections: log={wrong_log} phys={wrong_phys}')
        else:
            if not phys_loss:
                raise ValueError(f'expected PACKET_LOSS, got none (log={log_loss})')
            wrong_phys = {e for e in phys_loss if e not in exp_dir}
            if wrong_phys or log_loss:
                raise ValueError(f'wrong detections: phys={wrong_phys} log={log_loss}')

    if spec.get('expect_cong'):
        if not cong_links:
            raise ValueError('expected CONGESTION events, got none')
        status_cong = sum(1 for r in out[1:] if r.endswith(',CONGESTION'))
        if status_cong == 0:
            raise ValueError('no CONGESTION rows in meas.csv')
        req_up = spec.get('expect_cong_uplinks')
        if req_up and not (cong_links & req_up):
            raise ValueError(f'stateless uplink congestion not preserved: got {cong_links}')
    elif cong_links:
        raise ValueError(f'unexpected CONGESTION events: {cong_links}')

    if 'expect_pairs' in spec:
        seen = {}
        for r in out[1:]:
            f = r.split(',')
            if len(f) >= 10:
                seen.setdefault((int(f[3]), int(f[4])), set()).add(int(f[9]))
        if seen != spec['expect_pairs']:
            raise ValueError(f"OPP_PAIRS mismatch: got {seen}, expected {spec['expect_pairs']}")

    return dict(
        cache=f'{st}s/{sl}sl',
        detected=sorted(log_loss) if log_loss else sorted(phys_loss),
        failure_events=failures,
        cong_links=len(cong_links),
    )


def main():
    cases = make_cases()
    groups = sorted({v['group'] for v in cases.values()})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--binary', type=Path, default=ROOT / 'bin/SimAI_simulator')
    ap.add_argument('--output', type=Path, default=Path('active-measurement-results'))
    ap.add_argument('--case', default='all',
                    help=f"case name, group ({', '.join(groups)}), comma-separated list, or 'all'")
    ap.add_argument('--timeout', type=int, default=900)
    args = ap.parse_args()
    if args.output.exists():
        ap.error(f'{args.output} exists')

    selected = set(args.case.split(','))
    run_names = [
        name for name, spec in cases.items()
        if 'all' in selected or name in selected or spec['group'] in selected
    ]
    if not run_names:
        ap.error(f'no cases matched --case {args.case!r}')

    env = dict(os.environ, AS_NVLS_ENABLE='0', AS_PXN_ENABLE='0', AS_SEND_LAT='0')
    ok = True
    for name in run_names:
        spec = cases[name]
        folder = args.output / name
        write_case(folder, spec['topo'](), spec['tp'], spec['extra'],
                   msg_mb=spec.get('msg_mb', 16), measurement=spec.get('measurement', 'OPP'))
        threads = str(spec.get('threads', 1))
        with open(folder / 'run.log', 'w') as log:
            res = subprocess.run(
                [str(args.binary.resolve()), '-t', threads, '-w', 'workload.txt', '-n', 'topo.txt',
                 '-c', 'network.conf', '-s', 'system.txt', '-r', 'run'],
                cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
            )
        try:
            print(f'PASS {name}: {check(folder, res.returncode, spec)}')
        except ValueError as e:
            ok = False
            print(f'FAIL {name}: {e}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
