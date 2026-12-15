/*
 * av_safety_supervisor.c -- DesertGuard-QNX Phase 2 safety core (QNX 8.0).
 *
 * Single-threaded, deterministic QNX Neutrino process that:
 *
 *   1. Registers /dev/av_safety as a resource manager, so
 *          cat /dev/av_safety
 *      returns one live JSON status line, e.g.
 *          {"mrm_action":0,"mrm_name":"NORMAL","risk_score":0.001,
 *           "root_cause":0,"top_driver":"NONE","compute_us":12,
 *           "missed_deadlines":0,"frame_seq":42,"speed_limit_kph":80}
 *
 *   2. Exposes the named channel "desertguard_supervisor"
 *      (name_attach(NULL, ..., 0)); dubai_vehicle_sim MsgSend()s a packed
 *      60-byte sensor_frame_t and receives a packed 40-byte safety_reply_t
 *      via MsgReply().
 *
 *   3. Runs a native QNX pulse watchdog: timer_create(CLOCK_MONOTONIC) +
 *      SIGEV_PULSE_INIT, 250 ms one-shot, re-armed on every valid frame.
 *      A watchdog pulse escalates immediately to MRM_ESTOP with
 *      root_cause = 3 (PERCEPTION_FREEZE) and counts missed_deadlines.
 *
 *   4. Scores every frame with the Phase 1 edge-AI model
 *      (sensor_frame_to_features() + compute_risk_score(), no ML runtime),
 *      maps risk to a minimum-risk maneuver using
 *      AI_RISK_OPERATING_THRESHOLD and sends the live JSON status packet
 *      over non-blocking UDP to --host:--port (default 10.0.2.2:5555,
 *      QEMU user-mode networking).
 *
 * Concurrency: one dispatch loop serves resmgr reads, private frame
 * messages and watchdog pulses, so the shared state below is never
 * touched from more than one thread and needs no locks.
 *
 * Build (QNX SDP 8.0, from qnx/):  make
 * Run as root (pathmgr registration requires it on QNX):
 *      ./bin/av_safety_supervisor [--host <ip>] [--port <port>]
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>     /* S_IFCHR */
#include <time.h>
#include <unistd.h>

/* QNX Neutrino Resource Manager / dispatch APIs. */
#include <sys/iofunc.h>
#include <sys/dispatch.h>
#include <sys/neutrino.h>
#include <sys/netmgr.h>

#include "telemetry_contract.h"
#include "ai_risk_model.h"

/* ------------------------------------------------------------------ */
/* Constants                                                           */
/* ------------------------------------------------------------------ */
#define DG_SERVICE_NAME      "desertguard_supervisor"
#define DG_RESMGR_PATH       "/dev/av_safety"
#define DG_WD_TIMEOUT_MS     250        /* heartbeat watchdog window     */
#define DG_MSG_TYPE          ((int)(TELEMETRY_CONTRACT_MAGIC & 0xFFFFu))
#define DG_DEFAULT_HOST      "10.0.2.2" /* QEMU user-mode net gateway    */
#define DG_JSON_MAX          256

/* ------------------------------------------------------------------ */
/* Live supervisor state (single-threaded dispatch loop, no locking)   */
/* ------------------------------------------------------------------ */
typedef struct {
    /* last verdict (the JSON snapshot) */
    uint32_t frame_seq;
    double   risk_score;
    int      mrm_action;
    int      root_cause;
    int      top_driver_idx;
    uint32_t compute_us;
    uint32_t missed_deadlines;
    int      speed_limit_kph;
    bool     watchdog_latched;
    int      last_reported_mrm;

    /* watchdog timer */
    timer_t  wd_timer;
    int      wd_pulse_code;
    int      wd_coid;

    /* UDP status stream */
    int                udp_fd;
    struct sockaddr_in udp_dest;
    bool               udp_ok;
    uint32_t           udp_drops;
} supervisor_state_t;

static supervisor_state_t g;

/* Resource manager tables: static storage because resmgr_attach keeps
 * references to them for the lifetime of the loop. */
static resmgr_connect_funcs_t connect_funcs;
static resmgr_io_funcs_t     io_funcs;
static iofunc_attr_t         dev_attr;

/* ------------------------------------------------------------------ */
/* MRM / root-cause mapping                                            */
/* ------------------------------------------------------------------ */
static const char *mrm_name(int mrm)
{
    switch (mrm) {
    case MRM_NORMAL:       return "NORMAL";
    case MRM_SPEED_DERATE: return "SPEED_DERATE";
    case MRM_PULLOVER:     return "PULLOVER";
    case MRM_ESTOP:        return "ESTOP";
    default:               return "?";
    }
}

static int mrm_speed_kph(int mrm)
{
    switch (mrm) {
    case MRM_NORMAL:       return 80;
    case MRM_SPEED_DERATE: return 40;
    case MRM_PULLOVER:     return 15;
    default:               return 0;
    }
}

/*
 * MRM state mapping per the Phase 2 contract:
 *   risk <  AI_RISK_OPERATING_THRESHOLD          -> MRM_NORMAL       (80)
 *   AI_RISK_OPERATING_THRESHOLD <= risk < 0.50   -> MRM_SPEED_DERATE (40)
 *   0.50 <= risk < 0.85                          -> MRM_PULLOVER     (15)
 *   risk >= 0.85 (or watchdog timeout)           -> MRM_ESTOP         (0)
 */
static int mrm_for_risk(double risk)
{
    if (risk >= 0.85) {
        return MRM_ESTOP;
    }
    if (risk >= 0.50) {
        return MRM_PULLOVER;
    }
    if (risk >= (double)AI_RISK_OPERATING_THRESHOLD) {
        return MRM_SPEED_DERATE;
    }
    return MRM_NORMAL;
}

/*
 * Root cause from the explainability output:
 *   lidar_drop / glare / dLidar_dt   -> 1 SANDSTORM_LIDAR_DROP
 *   soc_temp / dT_dt                 -> 2 THERMAL_THROTTLE_50C
 *   latency / jitter / watchdog      -> 3 PERCEPTION_FREEZE
 *   anything else (incl. MRM_NORMAL) -> 0 NORMAL
 */
static int root_cause_for(int mrm, int top_driver_idx, bool watchdog)
{
    if (watchdog) {
        return 3; /* no data at all is a perception freeze by definition */
    }
    if (mrm == MRM_NORMAL) {
        return 0;
    }
    switch (top_driver_idx) {
    case 0: /* lidar_drop_pct */
    case 1: /* cam_dust_glare */
    case 6: /* dLidar_dt */
        return 1;
    case 2: /* soc_temp_c */
    case 5: /* dT_dt */
        return 2;
    case 3: /* perception_latency_ms */
    case 7: /* latency_jitter_ms */
        return 3;
    default:
        return 0; /* imu_drift_deg_s or no positive driver */
    }
}

static const char *top_driver_name(int idx)
{
    if (idx >= 0 && idx < AI_RISK_FEATURE_COUNT) {
        return ai_risk_feature_names[idx];
    }
    return "NONE";
}

/* ------------------------------------------------------------------ */
/* Live JSON status line                                               */
/* ------------------------------------------------------------------ */
/*
 * Field order matches the Phase 2 contract example exactly. The buffer
 * must have static storage: io_read hands ctp->iov (pointing at it) to
 * the resmgr library, which replies after the handler returns.
 */
static int build_status_json(char *buf, size_t cap)
{
    int n = snprintf(buf, cap,
        "{\"mrm_action\":%d,\"mrm_name\":\"%s\",\"risk_score\":%.3f,"
        "\"root_cause\":%d,\"top_driver\":\"%s\",\"compute_us\":%u,"
        "\"missed_deadlines\":%u,\"frame_seq\":%u,\"speed_limit_kph\":%d}",
        g.mrm_action, mrm_name(g.mrm_action), g.risk_score,
        g.root_cause, top_driver_name(g.top_driver_idx),
        g.compute_us, g.missed_deadlines,
        (unsigned)g.frame_seq, g.speed_limit_kph);
    if (n < 0) {
        buf[0] = '\0';
        return 0;
    }
    if ((size_t)n >= cap) {
        n = (int)cap - 1; /* keep the truncated, NUL-terminated line */
    }
    return n;
}

/* ------------------------------------------------------------------ */
/* Non-blocking UDP status stream                                      */
/* ------------------------------------------------------------------ */
static int udp_status_init(const char *host, const char *port)
{
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    int rc;
    int fd;
    int flags;

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;

    rc = getaddrinfo(host, port, &hints, &res);
    if (rc != 0 || res == NULL) {
        fprintf(stderr,
                "[supervisor] UDP: cannot resolve %s:%s (%s), status "
                "stream disabled\n",
                host, port, gai_strerror(rc));
        return -1;
    }

    memcpy(&g.udp_dest, res->ai_addr, sizeof(struct sockaddr_in));
    freeaddrinfo(res);

    fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd == -1) {
        perror("[supervisor] UDP: socket");
        return -1;
    }
    flags = fcntl(fd, F_GETFL);
    if (flags != -1) {
        (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK); /* non-blocking */
    }
    g.udp_fd = fd;
    g.udp_ok = true;
    return 0;
}

static void send_status_udp(void)
{
    char buf[DG_JSON_MAX];
    int n;

    if (!g.udp_ok) {
        return;
    }
    n = build_status_json(buf, sizeof(buf));
    if (n <= 0) {
        return;
    }
    if (sendto(g.udp_fd, buf, (size_t)n, 0,
               (struct sockaddr *)&g.udp_dest,
               sizeof(g.udp_dest)) == -1) {
        /* Non-blocking datagram socket: drops are expected when the
         * dashboard is not listening (e.g. ICMP port unreachable). */
        g.udp_drops++;
    }
}

/* ------------------------------------------------------------------ */
/* Watchdog timer (native QNX pulse, re-armed per frame)               */
/* ------------------------------------------------------------------ */
static void watchdog_rearm(void)
{
    struct itimerspec it;

    memset(&it, 0, sizeof(it));
    it.it_value.tv_nsec = (int64_t)DG_WD_TIMEOUT_MS * 1000000L;
    if (timer_settime(g.wd_timer, 0, &it, NULL) == -1) {
        perror("[supervisor] timer_settime");
    }
}

/*
 * Watchdog pulse handler: the 10 Hz producer missed its deadline.
 * Stay fail-safe: escalate to MRM_ESTOP, count the miss and re-arm so
 * a silent producer keeps incrementing missed_deadlines (4 Hz).
 */
static int watchdog_pulse_handler(message_context_t *ctp, int code,
                                  unsigned flags, void *handle)
{
    (void)ctp;
    (void)flags;
    (void)handle;

    if (code != g.wd_pulse_code) {
        return 0; /* not ours: ignore */
    }

    g.missed_deadlines++;
    g.watchdog_latched = true;
    g.mrm_action = MRM_ESTOP;
    g.root_cause = 3; /* PERCEPTION_FREEZE */
    g.speed_limit_kph = mrm_speed_kph(MRM_ESTOP);
    g.top_driver_idx = -1; /* no feature evidence: the failure is silence */

    fprintf(stderr,
            "[supervisor] WATCHDOG #%u: no sensor frame within %d ms "
            "-> MRM_ESTOP (root=PERCEPTION_FREEZE)\n",
            (unsigned)g.missed_deadlines, DG_WD_TIMEOUT_MS);

    watchdog_rearm();  /* keep counting while the producer stays silent */
    send_status_udp();
    return 0;
}

/* ------------------------------------------------------------------ */
/* Private message handler: 60-byte sensor_frame_t -> 40-byte reply    */
/* ------------------------------------------------------------------ */
static int handle_frame_msg(message_context_t *ctp, int type,
                            unsigned flags, void *handle)
{
    const sensor_frame_t *frame;
    safety_reply_t reply;
    double feat[AI_RISK_FEATURE_COUNT];
    struct timespec t0;
    struct timespec t1;
    struct timespec now;
    uint64_t delta_ns;
    double risk;
    int mrm;
    int cause;
    int top = -1;

    (void)flags;
    (void)handle;

    if (type != DG_MSG_TYPE) {
        return 0;
    }

    frame = (const sensor_frame_t *)ctp->msg;

    /* Contract validation before scoring. */
    if (frame->magic != TELEMETRY_CONTRACT_MAGIC ||
        frame->version != TELEMETRY_CONTRACT_VERSION) {
        fprintf(stderr,
                "[supervisor] invalid frame from rcvid %d: "
                "magic=0x%08" PRIx32 " version=%u -> EBADMSG\n",
                ctp->rcvid, (uint32_t)frame->magic,
                (unsigned)frame->version);
        MsgError(ctp->rcvid, EBADMSG);
        return 0;
    }

    /* Timed edge-AI inference (Phase 1 C99 model, zero dependencies). */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    sensor_frame_to_features(frame, feat);
    risk = compute_risk_score(feat, &top);
    mrm = mrm_for_risk(risk);
    cause = root_cause_for(mrm, top, false);

    memset(&reply, 0, sizeof(reply));
    reply.magic = TELEMETRY_CONTRACT_MAGIC;
    reply.version = TELEMETRY_CONTRACT_VERSION;
    reply.mrm_action = (uint8_t)mrm;
    reply.root_cause = (uint8_t)cause;
    clock_gettime(CLOCK_REALTIME, &now);
    reply.timestamp_ns = (uint64_t)now.tv_sec * 1000000000ULL +
                         (uint64_t)now.tv_nsec;
    reply.vehicle_id = frame->vehicle_id;
    reply.frame_seq = frame->frame_seq;
    reply.risk_score = (float)risk;
    reply.confidence = (float)fabs(2.0 * risk - 1.0);
    reply.top_driver_idx = (int8_t)((top > 127) ? 127 : top);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    delta_ns = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL +
               (uint64_t)(t1.tv_nsec - t0.tv_nsec);
    reply.compute_us = (uint32_t)(delta_ns / 1000ULL);

    /* Update the live snapshot, then reset the heartbeat watchdog:
     * the timer is one-shot, so a fresh arm equals a deadline reset. */
    g.frame_seq = frame->frame_seq;
    g.risk_score = risk;
    g.mrm_action = mrm;
    g.root_cause = cause;
    g.top_driver_idx = top;
    g.compute_us = reply.compute_us;
    g.speed_limit_kph = mrm_speed_kph(mrm);
    g.watchdog_latched = false;
    watchdog_rearm();

    if (mrm != g.last_reported_mrm) {
        g.last_reported_mrm = mrm;
        printf("[supervisor] MRM change: %-11s risk=%.3f root=%d "
               "(%s) driver=%s speed_limit=%d kph frame=%u\n",
               mrm_name(mrm), risk, cause,
               cause == 1 ? "SANDSTORM" :
               cause == 2 ? "THERMAL" :
               cause == 3 ? "FREEZE" : "NORMAL",
               top_driver_name(top), g.speed_limit_kph,
               (unsigned)frame->frame_seq);
        fflush(stdout);
    }

    /* 40-byte safety_reply_t back to the vehicle sim. */
    MsgReply(ctp->rcvid, EOK, &reply, sizeof(reply));
    send_status_udp();
    return 0;
}

/* ------------------------------------------------------------------ */
/* Resource manager: live JSON via cat /dev/av_safety                  */
/* ------------------------------------------------------------------ */
/*
 * One live status line per open(): the first read returns the JSON
 * snapshot (built fresh), subsequent reads return EOF so `cat` prints
 * exactly one line and exits. ocb->offset is per-open state.
 */
static int io_read(resmgr_context_t *ctp, io_read_t *msg, RESMGR_OCB_T *ocb)
{
    static char json_buf[DG_JSON_MAX];
    int status;
    size_t nbytes;
    int len;

    if ((status = iofunc_read_verify(ctp, msg, ocb, NULL)) != EOK) {
        return status;
    }
    if ((msg->i.xtype & _IO_XTYPE_MASK) != _IO_XTYPE_NONE) {
        return ENOSYS;
    }

    if (ocb->offset != 0) {
        /* Already served this open; report EOF. */
        _IO_SET_READ_NBYTES(ctp, 0);
        return _RESMGR_NPARTS(0);
    }

    len = build_status_json(json_buf, sizeof(json_buf));
    if (len <= 0) {
        _IO_SET_READ_NBYTES(ctp, 0);
        return _RESMGR_NPARTS(0);
    }

    nbytes = (size_t)len;
    if (nbytes > _IO_READ_GET_NBYTES(msg)) {
        nbytes = _IO_READ_GET_NBYTES(msg);
    }

    SETIOV(ctp->iov, json_buf, nbytes);
    _IO_SET_READ_NBYTES(ctp, nbytes);
    ocb->offset += nbytes; /* next read on this open returns EOF */
    if (msg->i.nbytes > 0) {
        ocb->attr->flags |= IOFUNC_ATTR_ATIME;
    }
    return _RESMGR_NPARTS(1);
}

/* ------------------------------------------------------------------ */
/* CLI + main                                                          */
/* ------------------------------------------------------------------ */
static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [--host <ip>] [--port <port>] [--help]\n"
        "  Live JSON status:\n"
        "    - cat /dev/av_safety          (one line per cat)\n"
        "    - UDP datagrams to <host>:<port> on every scored frame\n"
        "  Defaults: host 10.0.2.2, port 5555 (QEMU user-mode networking)\n",
        prog);
}

int main(int argc, char *argv[])
{
    const char *host = DG_DEFAULT_HOST;
    const char *port = "5555";
    name_attach_t *na;
    dispatch_t *dpp;
    dispatch_context_t *ctp;
    resmgr_attr_t rattr;
    struct sigevent ev;
    int i;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 ||
                   strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "[supervisor] unknown arg: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    memset(&g, 0, sizeof(g));
    g.top_driver_idx = -1;
    g.mrm_action = MRM_NORMAL;
    g.speed_limit_kph = mrm_speed_kph(MRM_NORMAL);
    g.last_reported_mrm = MRM_NORMAL;
    (void)udp_status_init(host, port);

    /* ---- 1. Named channel: desertguard_supervisor ------------------ */
    /* With dpp == NULL, name_attach() creates both the dispatch
     * structure and its channel; we run resmgr, private messages and
     * pulses on that single dispatch loop. */
    na = name_attach(NULL, DG_SERVICE_NAME, 0);
    if (na == NULL) {
        perror("[supervisor] name_attach");
        return 1;
    }
    if (na->dpp == NULL) {
        fprintf(stderr, "[supervisor] name_attach returned no dpp\n");
        return 1;
    }
    dpp = na->dpp;

    /* ---- 2. Resource manager: /dev/av_safety ---------------------- */
    iofunc_func_init(_RESMGR_CONNECT_NFUNCS, &connect_funcs,
                     _RESMGR_IO_NFUNCS, &io_funcs);
    io_funcs.read = io_read; /* everything else stays at the defaults */

    iofunc_attr_init(&dev_attr, S_IFCHR | 0666, 0, 0);

    memset(&rattr, 0, sizeof(rattr));
    rattr.nparts_max = 2;
    rattr.msg_max_size = 2048;

    if (resmgr_attach(dpp, &rattr, DG_RESMGR_PATH, _FTYPE_ANY, 0,
                      &connect_funcs, &io_funcs, &dev_attr) == -1) {
        perror("[supervisor] resmgr_attach /dev/av_safety");
        return 1;
    }

    /* ---- 3. Private 60-byte frame messages ------------------------ */
    /* The low 16 bits of TELEMETRY_CONTRACT_MAGIC (0x4731) are the
     * message type; that keeps the 60-byte sensor_frame_t wire format
     * identical to the CSV/IPC contract (little-endian QNX targets). */
    if (message_attach(dpp, NULL, DG_MSG_TYPE, DG_MSG_TYPE,
                       handle_frame_msg, NULL) == -1) {
        perror("[supervisor] message_attach");
        return 1;
    }

    /* ---- 4. 250 ms pulse watchdog --------------------------------- */
    g.wd_pulse_code = pulse_attach(dpp, MSG_FLAG_ALLOC_PULSE, 0,
                                    watchdog_pulse_handler, NULL);
    if (g.wd_pulse_code == -1) {
        perror("[supervisor] pulse_attach");
        return 1;
    }
    g.wd_coid = message_connect(dpp, MSG_FLAG_SIDE_CHANNEL);
    if (g.wd_coid == -1) {
        perror("[supervisor] message_connect");
        return 1;
    }
    SIGEV_PULSE_INIT(&ev, g.wd_coid, SIGEV_PULSE_PRIO_INHERIT,
                     g.wd_pulse_code, 0);
    if (timer_create(CLOCK_MONOTONIC, &ev, &g.wd_timer) == -1) {
        perror("[supervisor] timer_create");
        return 1;
    }
    watchdog_rearm(); /* fail-safe: ESTOP until the first frame */

    /* ---- 5. Run the single-threaded dispatch loop ------------------ */
    ctp = dispatch_context_alloc(dpp);
    if (ctp == NULL) {
        perror("[supervisor] dispatch_context_alloc");
        return 1;
    }

    printf("[supervisor] DesertGuard-QNX av_safety_supervisor "
           "(Phase 2, QNX 8.0)\n");
    printf("[supervisor] named channel : %s (chid=%d)\n",
           DG_SERVICE_NAME, na->chid);
    printf("[supervisor] resmgr        : %s (cat returns live JSON)\n",
           DG_RESMGR_PATH);
    printf("[supervisor] UDP status    : %s:%s (%s)\n",
           host, port, g.udp_ok ? "non-blocking" : "disabled");
    printf("[supervisor] AI model      : threshold=%.3f, 8 features\n",
           (double)AI_RISK_OPERATING_THRESHOLD);
    printf("[supervisor] watchdog      : %d ms pulse, fail-safe ESTOP\n",
           DG_WD_TIMEOUT_MS);
    fflush(stdout);

    for (;;) {
        if (dispatch_block(ctp) == NULL) {
            continue;
        }
        dispatch_handler(ctp);
    }

    /* Not reached (the name auto-detaches when the process dies). */
    return 0;
}
