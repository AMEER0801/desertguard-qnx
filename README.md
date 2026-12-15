# DesertGuard-QNX — Real-Time Edge-AI Safety Supervisor for L4 Robotaxis on QNX 8.0

**Demo Video (<3 min):** [Watch on YouTube](https://youtu.be/sjhWlSyCG4I)

DesertGuard-QNX is a real-time, fully-deterministic Edge-AI safety monitor for Level-4
autonomous taxis operating in Dubai. It runs as native QNX 8.0 processes: a vehicle
telemetry producer sends packed 60-byte sensor frames over QNX MsgSend/MsgReply IPC to a
safety supervisor that scores every frame with a Platt-calibrated logistic-regression model
compiled into pure C99 (no ML runtime, no heap, no locks), maps the risk to a graded
minimum-risk maneuver (MRM), and escalates to a hardware-style emergency stop through a
native 250 ms QNX pulse watchdog whenever the perception pipeline freezes.

---

## The Problem: L4 Safety at 50 °C, in Sand, at 10 Hz

Dubai is racing toward an L4 autonomous mobility ecosystem (RTA robotaxis, autonomous
last-mile fleets) — in one of the harshest computing environments on Earth:

| Threat | Physical reality | Consequence for an L4 stack |
| --- | --- | --- |
| **50 °C+ ambient heat** | Asphalt exceeds 70 °C; SoC junction temperatures ramp past their 80–86 °C derate points within minutes under sustained inference load | Thermal throttling silently inflates perception latency mid-traffic |
| **Sandstorms** | Beer–Lambert extinction: airborne dust drives LiDAR return-drop past 80 % and blinds cameras with dust/glare | Perception degrades gradually *while the planner still trusts it* |
| **Perception freezes** | A stalled/crashed perception node produces no errors — only silence | Nothing detects the freeze until the vehicle has already drifted |

An L4 stack cannot be allowed to discover any of these from a crash report. DesertGuard-QNX
turns them into a **measured, bounded-latency safety channel**:

- every 10 Hz frame gets a **calibrated fault probability** in a few microseconds,
- every verdict is an **explainable root cause** (optical / thermal / freeze),
- every fault is answered with a **graded MRM**: `NORMAL → SPEED_DERATE → PULLOVER → ESTOP`,
- and total silence is answered by the **QNX pulse watchdog** in at most 250 ms.

---

## Architecture

```mermaid
flowchart LR
    subgraph QNX["QNX 8.0 TARGET — deterministic safety core"]
        SIM["dubai_vehicle_sim\n10 Hz L4 robotaxi producer\n8-feature Dubai telemetry"]
        SUP["av_safety_supervisor\nname_attach(desertguard_supervisor)\nresmgr: /dev/av_safety\n250 ms pulse watchdog"]
        AIM["ai_risk_model.h\nC99 Platt-calibrated\nLogisticRegression"]
        SUP --- AIM
        SIM -- "MsgSend()\n60-byte sensor_frame_t" --> SUP
        SUP -- "MsgReply()\n40-byte safety_reply_t" --> SIM
    end

    subgraph HOST["HOST — Engineering Dashboard (aiohttp + Chart.js)"]
        SRV["dashboard/server.py\nUDP :5555 listener\nWebSocket /ws"]
        UI["dashboard/index.html\nMRM banner · risk + latency charts\nscenario injection buttons"]
        SRV --- UI
    end

    SUP -- "UDP :5555\nlive JSON status packet" --> SRV
    SRV -- "POST /scenario/{id}\nUDP :5556 ASCII '0'..'3'" --> SIM
```

The verdict pipeline inside `av_safety_supervisor` for every frame:

```
sensor_frame_t ──▶ magic/version check ──▶ sensor_frame_to_features() ──▶ compute_risk_score()
                                                                            │ risk = P(fault)
        ┌───────────────────────────────────────────────────────────────────┘
        ▼
  risk < 0.105 → MRM_NORMAL (80 kph)        risk ≥ 0.85  → MRM_ESTOP (0 kph)
  0.105–0.50   → MRM_SPEED_DERATE (40 kph)   watchdog 250 ms silence → MRM_ESTOP
  0.50–0.85    → MRM_PULLOVER (15 kph)
        │
        ▼
  root cause from top feature driver: lidar/glare/dLidar_dt → SANDSTORM(1),
  soc_temp/dT_dt → THERMAL(2), latency/jitter/watchdog → FREEZE(3)
```

---

## QNX 8.0 Technical Verification Map

| QNX 8.0 capability | Where to verify | Exact files & functions |
| --- | --- | --- |
| **Resource Manager** (`/dev/av_safety`) | `qnx/src/av_safety_supervisor.c` | `iofunc_func_init()` + `resmgr_attach()` register `/dev/av_safety`; custom `io_read()` returns exactly **one live JSON status line per `open()`** (`cat /dev/av_safety`); single `dispatch_block()` loop |
| **Native IPC** (`name_attach` / `name_open` / `MsgSend` / `MsgReply`) | `qnx/src/av_safety_supervisor.c`, `qnx/src/dubai_vehicle_sim.c` | supervisor: `name_attach(NULL, "desertguard_supervisor", 0)` + `message_attach()` (`_IO_MSG`), `handle_frame_msg()` validates `magic 0x44514731`/version (else `MsgError(rcvid, EBADMSG)`) and `MsgReply(rcvid, EOK, &reply, 40)`; sim: `connect_supervisor()` = `name_open()` with retry loop, `MsgSend(coid, &frame, 60, &reply, 40)`; ABI sizes compile-time-asserted in `qnx/include/telemetry_contract.h` (60-byte `sensor_frame_t`, 40-byte `safety_reply_t`) |
| **Pulse Watchdog Timer** | `qnx/src/av_safety_supervisor.c` | `timer_create(CLOCK_MONOTONIC, &ev)` with `SIGEV_PULSE_INIT` (250 ms one-shot), `pulse_attach()` → `watchdog_pulse_handler()`; every valid frame calls `watchdog_rearm()` (`timer_settime` reset); on timeout: `missed_deadlines++`, immediate `MRM_ESTOP`, `root_cause = 3` |
| **Deterministic C99 Edge-AI** | `qnx/include/ai_risk_model.h` (auto-generated, zero deps) | `compute_risk_score()` — Platt-calibrated logistic regression as C99 `static const` arrays + `exp()`; `AI_RISK_OPERATING_THRESHOLD 0.105`; returns `top_driver_idx` (largest positive contribution) for explainability; validated against scikit-learn to **8.88e-16** max probability error |
| **QNX SDP 8.0 Makefile** (`qcc -Vgcc_ntox86_64`) | `qnx/Makefile` | `CC ?= qcc`, `QCC_TARGET ?= gcc_ntox86_64` (override: `make QCC_TARGET=gcc_ntoaarch64le` for ARM targets), `-V$(QCC_TARGET) -std=gnu99 -O2 -Wall -Wextra`, `-lm -lsocket`, outputs `qnx/bin/`, `clean` target |
| **Non-blocking UDP status stream** | `qnx/src/av_safety_supervisor.c` | `udp_status_init()` (`O_NONBLOCK` `sendto`, drops are counted, never block the dispatch loop) → `build_status_json()` → host dashboard; scenario injection: `dubai_vehicle_sim` `drain_udp_cmds()` non-blocking listener on UDP :5556 |

---

## Reproducible Build & Run (QNX SDP 8.0 + QEMU x86_64)

### 0. Prerequisites

- **QNX SDP 8.0** with `qcc` on `PATH` (`QNX_HOST` / `QNX_TARGET` exported)
- **QEMU**: `qemu-system-x86_64` and a QNX 8.0 x86_64 BSP boot image (IFS) built from
  the standard QNX 8.0 x86_64 BSP (`make` inside the BSP produces the IFS)
- **Host dashboard**: Python 3.10+

### 1. Build the safety core (cross-compile)

```bash
cd qnx
make                                   # x86_64 (default: qcc -Vgcc_ntox86_64)
make QCC_TARGET=gcc_ntoaarch64le       # optional: ARM aarch64le target (i.MX8, R-Car)
ls -l bin/                              # → av_safety_supervisor, dubai_vehicle_sim
make clean                              # if needed
```

Both binaries compile warning-free with `-Wall -Wextra -std=gnu99`.

### 2. Boot the QNX 8.0 target in QEMU

QEMU user-mode networking: the QNX guest reaches the host at **10.0.2.2**, and the host
reaches the guest's UDP :5556 scenario port via `hostfwd`:

```bash
qemu-system-x86_64 -m 1G \
    -kernel <path-to-your-qnx80-x86_64-bsp>/images/ifs-qemu-x86_64.bin \
    -netdev user,id=net0,hostfwd=udp:127.0.0.1:5556-:5556 \
    -device e1000,netdev=net0 \
    -nographic
```

Verify you are on QNX 8.0 (and note the e1000 interface for the next step):

```sh
# QNX guest shell
uname -a          # QNX <host> 8.0.0 ... x86_64
pidin             # native QNX process inspector works
```

### 3. Deploy the two binaries to the target

Either bake them into your IFS build, or pull them live over QEMU user-mode networking
(10.0.2.2 is the host) — e.g. run an FTP server on the host and from the QNX shell:

```sh
# QNX guest shell
ftp 10.0.2.2      # binary; get av_safety_supervisor; get dubai_vehicle_sim
chmod +x av_safety_supervisor dubai_vehicle_sim
```

### 4. Run the safety core on the QNX target

```sh
# QNX guest shell (supervisor registers /dev/av_safety: run as root)
./av_safety_supervisor --host 10.0.2.2 --port 5555 &
./dubai_vehicle_sim --scenario 0 &

pidin                                    # both processes visible: native QNX threads/CHIDs
pidin arg                                # full command lines + priorities
cat /dev/av_safety                       # one live JSON line, e.g.:
# {"mrm_action":0,"mrm_name":"NORMAL","risk_score":0.006,"root_cause":0,
#  "top_driver":"NONE","compute_us":14,"missed_deadlines":0,"frame_seq":42,
#  "speed_limit_kph":80}
```

Push scenarios from the QNX shell itself (same UDP :5556 channel the dashboard uses):

```sh
# QNX guest shell
echo -n "1" | nc -w1 -u 127.0.0.1 5556    # sandstorm — watch MRM go SPEED_DERATE
```

### 5. Start the Host Engineering Dashboard

```bash
pip install -r dashboard/requirements.txt
python3 dashboard/server.py               # defaults: --http-port 8080 --udp-listen 5555
                                          #           --qnx-host 127.0.0.1 --qnx-port 5556
# open http://localhost:8080
```

The dashboard shows the color-coded MRM banner, live speed limit and missed-watchdog
counter, scrolling AI risk (with the 0.105 threshold line) and QNX execution-latency
charts, the explainable root cause + top feature driver, and the four Dubai scenario
injection buttons.

**No QNX target at hand?** Smoke the UI standalone — point the supervisor's UDP stream
at the same socket:

```bash
echo '{"mrm_action":2,"mrm_name":"PULLOVER","risk_score":0.613,"root_cause":1,"top_driver":"lidar_drop_pct","compute_us":21,"missed_deadlines":0,"frame_seq":301,"speed_limit_kph":15}' \
  | nc -w1 -u 127.0.0.1 5555
```

---

## Edge-AI Model — Evaluation Summary

Trained on physics-simulated Dubai telemetry (`ml/generate_dubai_telemetry.py`:
10,000 frames @ 10 Hz, 25 trips, 8 vehicles; Beer–Lambert LiDAR dust extinction,
first-order thermal model with 80/86 °C derate hysteresis, pipeline-stage latency
stacking). Exported to C99 by `ml/train_and_export.py`. Full details: `ml/metrics.json`.

| Metric (held-out test, 2,000 frames) | Value |
| --- | --- |
| ROC-AUC (fault vs normal, Platt-calibrated) | **0.9967** |
| Accuracy | 0.9820 |
| Precision / Recall / F1 | 0.9787 / 0.9892 / 0.9839 |
| Operating threshold (selected for safety recall) | **0.105** |
| **Recall @ 0.105** (faults caught before MRM escalate) | **0.9991** |
| Precision @ 0.105 | 0.9505 |
| Root-cause classifier accuracy (4-class) | 0.9895 (macro-F1 0.9884) |
| **Max C99 export probability error** (scikit-learn vs `ai_risk_model.h`) | **8.88e-16** |
| gcc smoke test (4 boundary vectors) | 3.39e-20 max error |

Why 0.105, not 0.5: at L4 the cost asymmetry is absolute — a missed true fault can kill,
a false derate costs one trip's comfort. The threshold buys 99.91 % fault recall while
still keeping 95 % precision. Weight signs were verified **physically monotonic**
(strong L2): more dust, more heat, more latency ⇒ never a lower risk score.

Runtime cost is measured, not asserted: every status packet carries `compute_us` —
the real `clock_gettime(CLOCK_MONOTONIC)` delta of one complete inference.

---

## Repository Layout

```
├── LICENSE                     MIT (2026)
├── README.md                   this file
├── ml/                         Phase 1 — dataset + training + C99 export
│   ├── generate_dubai_telemetry.py    physics simulation (4 regimes)
│   ├── train_and_export.py            train, calibrate, export, self-validate
│   ├── dubai_av_telemetry.csv         10,000 frames @ 10 Hz (25 trips / 8 vehicles)
│   └── metrics.json                    full evaluation report
├── qnx/                        Phase 2 — QNX 8.0 real-time safety core
│   ├── Makefile                       qcc -Vgcc_ntox86_64, clean target
│   ├── include/
│   │   ├── telemetry_contract.h      60/40-byte packed IPC ABI (fixed)
│   │   └── ai_risk_model.h           auto-generated C99 model (fixed)
│   └── src/
│       ├── av_safety_supervisor.c     /dev/av_safety resmgr + watchdog + UDP
│       └── dubai_vehicle_sim.c        10 Hz producer + live scenario switch
└── dashboard/                  Phase 3 — host engineering dashboard
    ├── requirements.txt               aiohttp
    ├── server.py                     UDP :5555 → WebSocket /ws, POST /scenario/{id}
    └── index.html                    single-file dark-mode Chart.js UI
```

## License

MIT — see [LICENSE](LICENSE).
