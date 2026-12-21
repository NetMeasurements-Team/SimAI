# Active Measurement (OmniPath Ping over SRv6)

Regression test and usage guide for **OmniPath Ping (OPP)** active measurement over SRv6 source routing in SimAI (`ns-3` backend).

## Running the regression suite

Build the simulator binary (for example `ns3.36.1-AstraSimNetwork` or `bin/SimAI_simulator`), then run [run.py](run.py):

```bash
python3 tests/ns3/active-measurement/run.py \
  --binary ns-3-alibabacloud/simulation/build/scratch/ns3.36.1-AstraSimNetwork \
  --output /tmp/opp-results
```

> Note: `--output` must point to a directory that does not yet exist.

### CLI options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--binary` | `bin/SimAI_simulator` | Path to the compiled SimAI ns-3 executable |
| `--output` | `active-measurement-results` | Output directory (created per run) |
| `--case` | `all` | Case name, topology/feature group (`leaf-spine`, `fattree`, `torus2d`, `torus3d`, `features`), comma-separated list, or `all` |
| `--timeout` | `900` | Per-case timeout in seconds |

Examples:

```bash
# Run only the 3-tier Fat-Tree cases
python3 tests/ns3/active-measurement/run.py --binary <bin> --output /tmp/opp-ft --case fattree

# Run specific cases
python3 tests/ns3/active-measurement/run.py --binary <bin> --output /tmp/opp-sub --case ls-congestion,torus2d-loss
```

### Test cases (17 total)

| Group | Case | Topology & Scenario | Expected Outcome |
| :--- | :--- | :--- | :--- |
| `leaf-spine` | `clean-opp`, `clean-opp-sr` | 4 leaves, 4 spines, 4 hosts (1/leaf), clean (GBN / SR) | 4 stateful / 4 stateless; 0 false positives |
| `leaf-spine` | `loss-opp`, `loss-opp-sr` | 4 leaves, 4 spines, 4 hosts, 5% loss on `(5,9)` (GBN / SR) | `PACKET_LOSS_LOGICAL_LINK` containing `(5,9)`/`(9,5)` |
| `leaf-spine` | `ls-loss-access` | 4 leaves, 4 spines, 8 hosts (2/leaf), 5% loss on host `0` <-> leaf `8` | Exact physical `PACKET_LOSS` on `(0,8)`/`(8,0)` |
| `features` | `ls-congestion` | 8-host Leaf-Spine, 10 Gbps uplinks `(8,12..15)`, `OPP_T_QDELAY 1` | `CONGESTION` on congested uplinks (stateless spine preserves uplink qdelay) |
| `features` | `ls-opp-pairs` | 8-host Leaf-Spine, `OPP_PAIRS [(0,1),(0,2)]` | Probes only `(0,1)` (1 intra-rack path) and `(0,2)` (4 inter-rack paths) |
| `features` | `ls-opp-pairs-no-qp` | 8-host Leaf-Spine, `OPP_PAIRS [(0,1),(0,7)]` | Aborts at `Finish()` (`OPP_PAIRS (0, 7) has no matching QP`) |
| `features` | `ls-opp-pairs-bad-host` | 8-host Leaf-Spine, `OPP_PAIRS [(0,8)]` | Aborts at `Setup()` (`is not a valid host`) |
| `features` | `ls-mtp-loss` | 8-host Leaf-Spine, `-t 2` (NS3_MTP), 5% loss on `(9,13)` | `PACKET_LOSS_LOGICAL_LINK` containing `(9,13)`/`(13,9)` |
| `fattree` | `ft4-clean` | 3-tier Fat-Tree `k=4` (16 hosts, 8 ToR, 8 Agg, 4 Core), clean | 16 stateful / 4 stateless; 0 false positives |
| `fattree` | `ft4-loss-tor-agg` | Fat-Tree `k=4`, 5% loss on ToR `16` <-> Agg `24` (stateful–stateful) | Exact physical `PACKET_LOSS` on `(16,24)`/`(24,16)` |
| `fattree` | `ft4-loss-agg-core` | Fat-Tree `k=4`, 5% loss on Agg `24` <-> Core `32` (stateful–stateless) | `PACKET_LOSS_LOGICAL_LINK` containing `(24,32)`/`(32,24)` |
| `torus2d` | `torus2d-clean` | 2D Torus `4x4` (16 hosts, 16 switches), clean | 16 stateful / 0 stateless; 0 false positives |
| `torus2d` | `torus2d-loss` | 2D Torus `4x4`, 5% loss on switch `16` <-> `17` | Exact physical `PACKET_LOSS` on `(16,17)`/`(17,16)` |
| `torus3d` | `torus3d-clean` | 3D Torus `2x2x2` (8 hosts, 8 switches), clean | 8 stateful / 0 stateless; 0 false positives |
| `torus3d` | `torus3d-loss` | 3D Torus `2x2x2`, 5% loss on switch `8` <-> `9` | Exact physical `PACKET_LOSS` on `(8,9)`/`(9,8)` |

## Enabling OPP in your own simulation

Add the following to your `network.conf` (SRv6 source routing is required):

```text
ENABLE_SOURCE_ROUTING 1
ACTIVE_MEASUREMENT OPP
MEAS_START 0
MEAS_PERIOD 500
OPP_T_EXPIRE 1000
OPP_T_QDELAY 100
```

### Configuration keys

| Key | Default | Units / Format | Description |
| :--- | :--- | :--- | :--- |
| `ACTIVE_MEASUREMENT` | `NONE` | `NONE` \| `OPP` (`OMNIPATH_PING`) | Enable or disable OPP |
| `MEAS_START` | `0` | us | Simulation time to start the first probing round |
| `MEAS_END` | `2100000000` | us | Simulation time after which no new rounds are scheduled |
| `MEAS_PERIOD` | `10000` | us | Stop period between `ROUND_END` and the next `ROUND_START` |
| `MEAS_OUTPUT_FILE` | `meas.csv` | filename | Per-task measurement log (prefixed by `-r <run_name>`) |
| `MEAS_REPORT_FILE` | `meas_report.csv` | filename | Anomaly & round event report (prefixed by `-r <run_name>`) |
| `OPP_PROBE_SIZE` | `100` | bytes | Wire size of OPP probe/ACK packets (excluding SRv6 header) |
| `OPP_M_INTRA` | `10` | count | Concurrent tokens per intra-rack `(srcTor, dstTor)` group |
| `OPP_M_INTER` | `10` | count | Concurrent tokens per inter-rack `(srcTor, dstTor)` group |
| `OPP_T_EXPIRE` | `10000` | us | Per-hop OP cache expiration base (`remHop * OPP_T_EXPIRE`) |
| `OPP_T_QDELAY` | `100` | us | Queueing delay threshold for reporting `CONGESTION` |
| `OPP_HOST_PROC_DELAY` | `0` | ns | Destination host processing delay before replying with OPP ACK |
| `OPP_IDLE_STOP` | `1000000` | us | Pause probing if no data packets are sent for this duration (`0` disables) |
| `OPP_PAIRS` | *(empty = all QPs)* | `[(src,dst),...]` | Restrict probing to specific host pairs (e.g. `OPP_PAIRS [(0,1),(0,2)]`). Aborts if a node is not a valid host or never has a matching QP. |

### Topology behavior

`SetupActiveMeasurement()` automatically classifies switches by BFS distance from hosts:
- **Multi-tier Clos (Leaf-Spine, 3-tier Fat-Tree)**: top-tier switches (Spine / Core) are configured as **stateless** (`OppStateful=false`); lower tiers (ToR / Agg) maintain an OP cache (`OppStateful=true`). Losses on links adjacent to a stateless switch are reported as 2-hop logical links (`PACKET_LOSS_LOGICAL_LINK`).
- **Torus (2D / 3D)**: every switch is directly attached to hosts (`maxTier = 1`), so all switches are stateful and losses are localized to exact physical links (`PACKET_LOSS`).

## Output files

When invoked with `-r <run>`, the simulator writes `<run>.<MEAS_OUTPUT_FILE>` and `<run>.<MEAS_REPORT_FILE>` in the working directory:

- **`<run>.meas.csv`**: one row per completed probing task (`OPP_TASK`, or `OPP_TASK_P2` for loop localization Phase 2) with `round, src, dst, sport, dport, token, seq, paths, acked_paths, rtt_ns, max_qdelay_ns, cong_from, cong_to, faulty_from, faulty_to, faulty_next, loop, status`.
  - Possible `status` values: `OK`, `CONGESTION`, `LOSS`, `TIMEOUT`, `INCOMPLETE`, `LOOP`, `LOOP_P2_LOCALIZED`, `LOOP_P2_UNRESOLVED`.
- **`<run>.meas_report.csv`**: structured event log (`time_ns,detector,event,a,b,detail`):
  - `ROUND_START` / `ROUND_END`: per-ToR round lifecycle and summary counters.
  - `PACKET_LOSS`: exact physical link `(a, b)` where loss occurred.
  - `PACKET_LOSS_LOGICAL_LINK`: 2-hop logical link `(a, b)` with `next=<c>` across a stateless top-tier switch `b`.
  - `CONGESTION`: link `(a, b)` whose queueing delay exceeded `OPP_T_QDELAY` (`qdelay_ns=...`).
  - `FORWARDING_LOOP`: Phase 1 loop detection (`remHop` mismatch at a stateful switch).
  - `MISCONFIGURED_SWITCH`: Phase 2 loop localization result (`phase=2_direct` or `phase=2` after per-switch ACL re-injection; `ROUND_END` and `MEAS_PERIOD` wait until Phase 2 completes).
  - `SUMMARY`: aggregate run statistics (rounds, tasks, probes/ACKs, switch hops, OP cache peak/average entries).
