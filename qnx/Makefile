# ─────────────────────────────────────────────────────────────────────────────
# DesertGuard-QNX -- QNX 8.0 real-time multi-process safety core (Phase 2)
#
# EXACT BUILD COMMAND (QNX SDP 8.0, from this qnx/ directory):
#
#     make                                # x86_64 target (default)
#     make QCC_TARGET=gcc_ntoaarch64le    # ARM aarch64le target (i.MX8, R-Car)
#     make clean                           # remove build outputs
#
# Prerequisites:
#   - QNX SDP 8.0 installed (qcc on PATH, QNX_HOST / QNX_TARGET exported)
#   - both binaries link against libc (resmgr, dispatch, name_*), libsocket
#     (UDP) and libm (the inline edge-AI model in ai_risk_model.h).
#
# Outputs:
#   qnx/bin/av_safety_supervisor   run as root: ./bin/av_safety_supervisor
#   qnx/bin/dubai_vehicle_sim      ./bin/dubai_vehicle_sim --scenario 0
#
# Deploy on the QNX target:
#   supervisor: ./bin/av_safety_supervisor --host 10.0.2.2 --port 5555
#   sim:        ./bin/dubai_vehicle_sim --scenario 1
#   dashboard:  cat /dev/av_safety            (one live JSON line per cat)
#               nc -lu 5555                   (live UDP status stream)
# ─────────────────────────────────────────────────────────────────────────────

# CC ?= qcc -- expressed with an origin check because make's built-in
# default CC=cc would otherwise win over ?=. Command-line overrides still
# work:  make CC=/opt/qnx800/host/linux/x86_64/usr/bin/qcc
ifeq ($(origin CC),default)
CC         = qcc
endif
QCC_TARGET ?= gcc_ntox86_64
CFLAGS     ?= -V$(QCC_TARGET) -std=gnu99 -O2 -Wall -Wextra -Iinclude
LDLIBS     ?= -lm -lsocket

BIN     := bin
HDRS    := include/telemetry_contract.h include/ai_risk_model.h
SUP     := $(BIN)/av_safety_supervisor
SIM     := $(BIN)/dubai_vehicle_sim

.PHONY: all clean

all: $(SUP) $(SIM)

# qcc compiles and links in one invocation (QNX SDP 8.0 toolchain).
$(SUP): src/av_safety_supervisor.c $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/av_safety_supervisor.c $(LDLIBS)

$(SIM): src/dubai_vehicle_sim.c $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/dubai_vehicle_sim.c $(LDLIBS)

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)
