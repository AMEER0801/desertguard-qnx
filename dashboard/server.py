#!/usr/bin/env python3
"""DesertGuard-QNX -- Host Engineering Dashboard server.

Bridges the live QNX 8.0 safety core to a browser in three directions:

  1. UDP :5555 (listener)  <- av_safety_supervisor live JSON status packets
     (exact fields: mrm_action, mrm_name, risk_score, root_cause, top_driver,
      compute_us, missed_deadlines, frame_seq, speed_limit_kph)
  2. WebSocket /ws (server) -> every connected dashboard browser client
  3. POST /scenario/{id}    -> ASCII "0"/"1"/"2"/"3" datagram to the
     dubai_vehicle_sim UDP scenario listener on --qnx-host:--qnx-port
     (default 127.0.0.1:5556, forwarded into the QNX QEMU guest)

Also serves this directory's index.html on http://localhost:8080.

Usage:
    python3 dashboard/server.py \
        [--http-port 8080] [--udp-listen 5555] \
        [--qnx-host 127.0.0.1] [--qnx-port 5556]

QEMU note: the supervisor pushes UDP to 10.0.2.2:5555 (QEMU user-mode
networking gateway = host), which needs no forwarding. Scenario commands
travel host -> guest, so launch QEMU with a UDP hostfwd for port 5556:
    -netdev user,id=net0,hostfwd=udp:127.0.0.1:5556-:5556 \
    -device e1000,netdev=net0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import socket
import sys
from pathlib import Path

try:
    from aiohttp import WSMsgType, web
except ImportError as exc:  # pragma: no cover
    sys.stderr.write(
        "error: aiohttp is required. Install with:\n"
        "    pip install -r dashboard/requirements.txt\n"
    )
    raise SystemExit(2) from exc

LOG = logging.getLogger("desertguard.dashboard")

DASHBOARD_DIR = Path(__file__).resolve().parent
INDEX_HTML = DASHBOARD_DIR / "index.html"
VALID_SCENARIOS = ("0", "1", "2", "3")

# Fields the QNX supervisor guarantees in every status packet. Used only to
# sanity-check datagrams; the browser consumes the packet as-is.
REQUIRED_FIELDS = (
    "mrm_action",
    "mrm_name",
    "risk_score",
    "root_cause",
    "top_driver",
    "compute_us",
    "missed_deadlines",
    "frame_seq",
    "speed_limit_kph",
)


class DashboardState:
    """Shared state: WebSocket client set, last packet, QNX command target."""

    def __init__(self, qnx_host: str, qnx_port: int) -> None:
        self.clients: set = set()
        self.last_packet: dict | None = None
        self.qnx_host = qnx_host
        self.qnx_port = qnx_port
        self.packets_rx = 0
        self.packets_dropped = 0
        self.scenarios_sent = 0
        self._cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def close(self) -> None:
        self._cmd_sock.close()

    async def broadcast(self, packet: dict) -> None:
        """Push one telemetry packet to every connected browser client."""
        self.last_packet = packet
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json(packet)
            except (ConnectionResetError, RuntimeError, asyncio.CancelledError):
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)
            LOG.info("websocket client %s removed", ws)

    def send_scenario(self, digit: str) -> tuple[bool, str]:
        """Send an ASCII scenario digit to the QNX vehicle sim via UDP."""
        try:
            self._cmd_sock.sendto(
                digit.encode("ascii"), (self.qnx_host, self.qnx_port)
            )
        except OSError as exc:
            return False, f"sendto({self.qnx_host}:{self.qnx_port}) failed: {exc}"
        self.scenarios_sent += 1
        return True, f"scenario {digit} sent to {self.qnx_host}:{self.qnx_port}"


class TelemetryProtocol(asyncio.DatagramProtocol):
    """asyncio UDP endpoint consuming av_safety_supervisor status packets."""

    def __init__(self, state: DashboardState) -> None:
        self.state = state

    def datagram_received(self, data: bytes, addr) -> None:  # type: ignore[override]
        try:
            packet = json.loads(data.decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.state.packets_dropped += 1
            LOG.warning("malformed datagram from %s dropped (%d bytes)",
                        addr, len(data))
            return
        if not isinstance(packet, dict) or not all(
            field in packet for field in REQUIRED_FIELDS
        ):
            self.state.packets_dropped += 1
            LOG.warning("datagram from %s missing required fields, dropped", addr)
            return

        self.state.packets_rx += 1
        # datagram_received runs on the event loop; schedule the broadcast so
        # slow WebSocket clients can never block the UDP receive path.
        asyncio.get_running_loop().create_task(self.state.broadcast(packet))


# --------------------------------------------------------------------------
# HTTP / WebSocket handlers
# --------------------------------------------------------------------------

async def index(_request: web.Request) -> web.StreamResponse:
    return web.FileResponse(INDEX_HTML)


async def websocket_handler(request: web.Request) -> web.WebSocketResponse:
    state: DashboardState = request.app["state"]
    ws = web.WebSocketResponse(heartbeat=30.0)
    await ws.prepare(request)

    state.clients.add(ws)
    LOG.info("websocket client connected (%d total)", len(state.clients))

    # Paint the last known verdict immediately so the UI is never blank.
    if state.last_packet is not None:
        await ws.send_json(state.last_packet)

    try:
        async for msg in ws:
            if msg.type == WSMsgType.ERROR:
                LOG.warning("websocket error: %s", ws.exception())
                break
    finally:
        state.clients.discard(ws)
        LOG.info("websocket client disconnected (%d total)", len(state.clients))
    return ws


async def post_scenario(request: web.Request) -> web.Response:
    state: DashboardState = request.app["state"]
    scenario_id = request.match_info["scenario_id"]

    if scenario_id not in VALID_SCENARIOS:
        return web.json_response(
            {"status": "error",
             "error": "scenario id must be one of 0, 1, 2 or 3"},
            status=400,
        )

    ok, detail = state.send_scenario(scenario_id)
    if not ok:
        return web.json_response(
            {"status": "error", "error": detail}, status=502
        )
    return web.json_response(
        {"status": "ok", "scenario": int(scenario_id), "detail": detail}
    )


async def get_health(request: web.Request) -> web.Response:
    """Liveness + counters, handy during demos and smoke tests."""
    state: DashboardState = request.app["state"]
    return web.json_response({
        "status": "ok",
        "websocket_clients": len(state.clients),
        "telemetry_packets_rx": state.packets_rx,
        "telemetry_packets_dropped": state.packets_dropped,
        "scenarios_sent": state.scenarios_sent,
        "qnx_cmd_target": f"{state.qnx_host}:{state.qnx_port}",
    })


# --------------------------------------------------------------------------
# App lifecycle
# --------------------------------------------------------------------------

async def on_startup(app: web.Application) -> None:
    state: DashboardState = app["state"]
    loop = asyncio.get_running_loop()
    transport, _protocol = await loop.create_datagram_endpoint(
        lambda: TelemetryProtocol(state),
        local_addr=("0.0.0.0", app["udp_listen_port"]),
    )
    app["udp_transport"] = transport
    LOG.info("UDP telemetry listener on 0.0.0.0:%d", app["udp_listen_port"])


async def on_cleanup(app: web.Application) -> None:
    transport = app.get("udp_transport")
    if transport is not None:
        transport.close()
    app["state"].close()


def build_app(args: argparse.Namespace) -> web.Application:
    app = web.Application()
    state = DashboardState(args.qnx_host, args.qnx_port)
    app["state"] = state
    app["udp_listen_port"] = args.udp_listen

    app.router.add_get("/", index)
    app.router.add_get("/ws", websocket_handler)
    app.router.add_post("/scenario/{scenario_id}", post_scenario)
    app.router.add_get("/health", get_health)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="server.py",
        description="DesertGuard-QNX host engineering dashboard: WebSocket UI "
                    "fed by QNX av_safety_supervisor UDP status packets, with "
                    "scenario injection back into dubai_vehicle_sim.",
    )
    parser.add_argument("--http-port", type=int, default=8080,
                        help="HTTP port for the dashboard UI (default: 8080)")
    parser.add_argument("--udp-listen", type=int, default=5555,
                        help="UDP port receiving supervisor JSON status "
                             "packets (default: 5555)")
    parser.add_argument("--qnx-host", default="127.0.0.1",
                        help="host running dubai_vehicle_sim's UDP scenario "
                             "listener (default: 127.0.0.1; QEMU hostfwd)")
    parser.add_argument("--qnx-port", type=int, default=5556,
                        help="UDP scenario port of dubai_vehicle_sim "
                             "(default: 5556)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    app = build_app(args)

    print("=" * 72)
    print("DesertGuard-QNX -- Host Engineering Dashboard")
    print(f"  UI          : http://localhost:{args.http_port}")
    print(f"  WebSocket   : ws://localhost:{args.http_port}/ws")
    print(f"  UDP listen  : 0.0.0.0:{args.udp_listen}  (av_safety_supervisor status)")
    print(f"  Scenario TX : {args.qnx_host}:{args.qnx_port}  (dubai_vehicle_sim)")
    print("=" * 72)
    LOG.info("starting aiohttp dashboard (press Ctrl+C to stop)")

    web.run_app(app, host="0.0.0.0", port=args.http_port,
                print=None, access_log_format='%r -> %s %Tfs')


if __name__ == "__main__":
    main()
