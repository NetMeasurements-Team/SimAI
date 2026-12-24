# Active Measurement (OmniPath Ping over SRv6)

Regression test and usage guide for **OmniPath Ping (OPP)** active measurement over SRv6 source routing in SimAI (`ns-3` backend).

## Supported topologies

| Topology | OPP | SpraySense |
| :--- | :--- | :--- |
| Leaf-Spine (2-tier Fat-Tree) | Yes | Yes |
| Spectrum-X, DCN+ (single ToR) | Yes | Yes |
| AlibabaHPN, dual plane (`--dp`) | Yes | Yes |
| AlibabaHPN single plane, DCN+ dual ToR (`--dt`) | Yes | Yes (dual-homed hosts are not discussed in the paper) |
| 3-tier Fat-Tree | Yes | **Partial**, outside the paper (§6: future work): ToR-Agg links are named, Agg-Core losses only give `PATH_FAILURE` |
| 2D / 3D Torus | Yes | **No** |

> SpraySense does not check the topology: on an unsupported one it runs and may report no failure even when a link is lossy.

> With only 2 uplinks per switch (2-spine Leaf-Spine, `k=4` Fat-Tree) SpraySense can miss even heavy losses: a lost ACK makes the sender resend a packet that had arrived, and these duplicates fill the gap left by the lost data.

SpraySense also needs:

- uplinks of equal speed, since the test expects an equal share of packets on every spine;
- traffic between at least three leaves to name the faulty link (`LINK_LOCALIZED`); with only two, it reports just the path (`PATH_FAILURE`).

OPP names the exact link, except across a stateless Spine or Core, where it reports the whole segment (`PACKET_LOSS_LOGICAL_LINK`, e.g. Leaf-Spine-Leaf). SpraySense cannot detect losses on host links, and neither detector sees a link that no active flow uses.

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
| `--case` | `all` | Case name, topology/feature group (`leaf-spine`, `fattree`, `torus2d`, `torus3d`, `features`, `spraysense`), comma-separated list, or `all` |
| `--timeout` | `900` | Per-case timeout in seconds |

Examples:

```bash
# Run only the 3-tier Fat-Tree cases
python3 tests/ns3/active-measurement/run.py --binary <bin> --output /tmp/opp-ft --case fattree

# Run only SpraySense across RANDOM, JSQ2, and EQUAL_SPLIT
python3 tests/ns3/active-measurement/run.py --binary <bin> --output /tmp/ss --case spraysense

# Run specific cases
python3 tests/ns3/active-measurement/run.py --binary <bin> --output /tmp/opp-sub --case ls-congestion,ss-loss-equal-split
```

### Test cases (30 total)

| Group | Case | Topology & Scenario | Expected Outcome |
| :--- | :--- | :--- | :--- |
| `leaf-spine` | `clean-opp`, `clean-opp-sr` | 4 leaves, 4 spines, 4 hosts (1/leaf), clean (GBN / SR) | 4 stateful / 4 stateless; 0 false positives |
| `leaf-spine` | `loss-opp`, `loss-opp-sr` | 4 leaves, 4 spines, 4 hosts, 5% loss on `(5,9)` (GBN / SR) | `PACKET_LOSS_LOGICAL_LINK` containing `(5,9)`/`(9,5)` |
| `leaf-spine` | `ls-loss-dual-tor` | 4 dual-homed hosts, 4 leaves, 2 spines, 5% loss on `(4,8)` | `PACKET_LOSS_LOGICAL_LINK` always contains `(4,8)` |
| `leaf-spine` | `ls-loss-access` | 4 leaves, 4 spines, 8 hosts (2/leaf), 5% loss on host `0` <-> leaf `8` | Exact physical `PACKET_LOSS` on `(0,8)`/`(8,0)` |
| `features` | `ls-congestion` | 8-host Leaf-Spine (2 spines), 25 Gbps uplinks `(8,12..13)`, `OPP_T_QDELAY 1` | `CONGESTION` on congested uplinks (stateless spine preserves uplink qdelay) |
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
| `spraysense` | `ss-clean-random`, `ss-loss-random` | 4-leaf/4-spine, `SR_SPRAY_MODE RANDOM`, clean / 8% loss on `(5,9)` | 0 false positives; faulty link localized |
| `spraysense` | `ss-clean-jsq2`, `ss-loss-jsq2` | 4-leaf/4-spine, `SR_SPRAY_MODE JSQ2`, `SS_SENSITIVITY 1.2`, clean / 5% loss on `(5,9)` | 0 false positives; faulty link localized |
| `spraysense` | `ss-clean-equal-split`, `ss-loss-equal-split` | 4-leaf/4-spine, `SR_SPRAY_MODE EQUAL_SPLIT`, clean / 5% loss on `(5,9)` | Zero variance (`\|cnt-exp\| <= 2`); faulty link localized |
| `spraysense` | `ss-slow-spine-jsq2`, `ss-slow-spine-equal-split` | Clean, one spine with 5 us links instead of 1 us | 0 false positives |
| `spraysense` | `ss-missing-link-jsq2`, `ss-missing-link-jsq2-noprio` | Clean, one known-missing link and competing flows (Paper Fig. 3) | 0 false positives with prioritization, false positives without |
| `spraysense` | `ss-ring-localize` | Single ring over 4 leaves, `JSQ2`, 5% loss on `(5,9)` | Link localized from the leaf's incoming and outgoing flows (Paper Fig. 5) |
| `spraysense` | `ss-pfc-discard` | 8-host Leaf-Spine, slow link `(9,12)`, no send window: spine `12` pauses the source leaf | Flow hit by PFC is discarded once and never tested; other flows are measured |

## Enabling OPP or SpraySense in your own simulation

Add the following to your `network.conf` (SRv6 source routing is required):

```text
ENABLE_SOURCE_ROUTING 1
SR_SPRAY_MODE EQUAL_SPLIT    # RANDOM (default) | JSQ2 | EQUAL_SPLIT
ACTIVE_MEASUREMENT SPRAYSENSE # OPP | SPRAYSENSE | NONE
MEAS_START 0
MEAS_PERIOD 0
```

### Configuration keys

| Key | Default | Units / Format | Description |
| :--- | :--- | :--- | :--- |
| `SR_SPRAY_MODE` | `RANDOM` | `RANDOM` \| `JSQ2` \| `EQUAL_SPLIT` | SRv6 per-packet spraying policy (uniform random, power-of-2-choices shortest queue, or per-flow round-robin) |
| `ACTIVE_MEASUREMENT` | `NONE` | `NONE` \| `OPP` \| `SPRAYSENSE` | Enable OPP or SpraySense |
| `MEAS_START` | `0` | us | Simulation time to start measurement |
| `MEAS_END` | `2100000000` | us | Simulation time after which no new rounds/flows are measured |
| `MEAS_PERIOD` | `10000` | us | Stop period between rounds (OPP) or measured flows (SpraySense) |
| `MEAS_OUTPUT_FILE` | `meas.csv` | filename | Per-task / per-test measurement log (prefixed by `-r <run_name>`) |
| `MEAS_REPORT_FILE` | `meas_report.csv` | filename | Anomaly & round event report (prefixed by `-r <run_name>`) |
| `OPP_PROBE_SIZE` | `100` | bytes | Wire size of OPP probe/ACK packets (excluding SRv6 header) |
| `OPP_M_INTRA` | `10` | count | Concurrent tokens per source ToR, intra-rack probes (Paper `m1`) |
| `OPP_M_INTER` | `10` | count | Concurrent tokens per `(srcTor, dstTor)` in Leaf-spine, per source ToR for intra-PoD probes in Fat-tree (Paper `m2`) |
| `OPP_M_INTER_POD` | `1` | count | Concurrent tokens per `(srcTor, destination PoD)` in Fat-tree (Paper `m3`) |
| `OPP_M_SWITCHLESS` | `1` | count | Concurrent tokens per source ToR in switchless topologies (Paper `m`) |
| `OPP_T_EXPIRE` | `10000` | us | Per-hop OP cache expiration base (`remHop * OPP_T_EXPIRE`) |
| `OPP_T_QDELAY` | `100` | us | Queueing delay threshold for reporting `CONGESTION` |
| `OPP_HOST_PROC_DELAY` | `0` | ns | Destination host processing delay before replying with OPP ACK |
| `OPP_IDLE_STOP` | `1000000` | us | Pause OPP probing if no data packets are sent for this duration (`0` disables) |
| `OPP_PAIRS` | *(empty = all QPs)* | `[(src,dst),...]` | Restrict OPP probing to specific host pairs (e.g. `OPP_PAIRS [(0,1),(0,2)]`). Aborts if invalid or unmatched. |
| `SS_PRIORITIZE` | `1` | `0` \| `1` | Isolate the measured flow in a strict-priority queue at the source leaf (Paper §3.2) |
| `SS_PRIORITY_QUEUE` | `1` | `1..7` (`!= 3`) | Switch egress queue reserved for SpraySense prioritized flows |
| `SS_SENSITIVITY` | `4.0` | float | Z-test sensitivity `s` for all spraying modes (`RANDOM`/`JSQ2`/`EQUAL_SPLIT`; lower calibrated values can be used for `JSQ2`/`EQUAL_SPLIT`, Paper §3.5, Fig. 10, Table 3) |
| `SS_MIN_PKTS_PER_PATH` | `10000` | packets | Minimum expected packets per path before running a statistical test |
| `SS_ANNOUNCE_SIZE` | `17` | bytes | Size of in-band flow announcement packet (Paper §3.3) |
| `SS_RESET_INTERVAL` | `60000000` | us | Periodic reset interval for source-leaf destination bitmaps (Paper §3.4/§4.1) |
| `SS_LOCALIZE_MIN_REPORTS` | `2` | count | Minimum distinct leaf-pair failure reports required for intersection localization (Paper §3.6) |

### Topology behavior

- **OPP**: `SetupActiveMeasurement()` classifies switches by BFS distance from hosts — top-tier switches (Spine / Core) are **stateless**, lower tiers (ToR / Agg) and all Torus switches are **stateful**.
- **SpraySense**: Designed for 2-tier Leaf-Spine topologies (Paper §2); source leaves select 1 cross-leaf flow at a time in coordination-free round-robin, prioritize it in `SS_PRIORITY_QUEUE` at the source leaf only, discard measurements if PFC pauses occur (Paper §4.2), and destination leaves test per-upstream counts against the expected SRv6 distribution using the paper's unified Z-test threshold (`X_i < lambda - s*sqrt(lambda)` for `RANDOM`, `JSQ2`, and `EQUAL_SPLIT`/RR; Paper §3.5, Fig. 10, Table 3).

## Output files

When invoked with `-r <run>`, the simulator writes `<run>.<MEAS_OUTPUT_FILE>` and `<run>.<MEAS_REPORT_FILE>` in the working directory:

- **`<run>.meas.csv`**:
  - **OPP**: `OPP_TASK` / `OPP_TASK_P2` rows with status `OK`, `CONGESTION`, `LOSS`, `TIMEOUT`, `INCOMPLETE`, `LOOP`, `LOOP_P2_LOCALIZED`, `LOOP_P2_UNRESOLVED`.
  - **SpraySense**: `SS_FLOW` (`MEASURED` / `DISCARDED`) and `SS_TEST` (`PASS` / `FAIL`) rows with per-path `packets`, `expected`, `threshold`, and `z`.
- **`<run>.meas_report.csv`**: structured event log (`time_ns,detector,event,a,b,detail`):
  - **OPP**: `ROUND_START`, `ROUND_END`, `PACKET_LOSS`, `PACKET_LOSS_LOGICAL_LINK`, `CONGESTION`, `FORWARDING_LOOP`, `MISCONFIGURED_SWITCH`, `SUMMARY`.
  - **SpraySense**: `SELECT`, `INSTANCE_END`, `PATH_FAILURE`, `LINK_LOCALIZED`, `SUMMARY`.

## Calibrating SpraySense for `JSQ2`

By default, SpraySense uses the conservative Binomial bound (`SS_SENSITIVITY 4.0`), which guarantees ~0% false positives on any supported topology and prints a warning when `SR_SPRAY_MODE JSQ2` is active without an explicit `SS_SENSITIVITY`. To compute a tighter topology-specific `(SS_SENSITIVITY, SS_MIN_PKTS_PER_PATH)` bound (Paper §5.3), run [calibrate_jsq2.py](calibrate_jsq2.py):

```bash
# Auto-calibrate on a custom 2-tier topology file and verify against 5% link loss
python3 tests/ns3/active-measurement/calibrate_jsq2.py \
  --binary ns-3-alibabacloud/simulation/build/scratch/ns3.36.1-AstraSimNetwork \
  --topo path/to/topo.txt \
  --verify-loss 0.05

# Or generate a Leaf-Spine topology directly
python3 tests/ns3/active-measurement/calibrate_jsq2.py \
  --binary ns-3-alibabacloud/simulation/build/scratch/ns3.36.1-AstraSimNetwork \
  --leaves 4 --spines 4 --hosts-per-leaf 1 \
  --verify-loss 0.05
```
