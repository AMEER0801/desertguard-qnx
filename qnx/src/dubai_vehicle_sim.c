/*
 * dubai_vehicle_sim.c -- DesertGuard-QNX Phase 2 Dubai robotaxi simulator.
 *
 * QNX 8.0 native C99 process that emulates one L4 robotaxi driving in
 * Dubai (Jumeirah cruise, sandstorm, 50 C thermal soak, perception
 * freeze). It is the 10 Hz producer for av_safety_supervisor:
 *
 *   - connects via name_open("desertguard_supervisor") with a retry loop
 *   - every 100 ms sends a packed 60-byte sensor_frame_t via MsgSend()
 *     and prints the 40-byte safety_reply_t verdict as a compact line
 *   - scenarios can be switched live, in two ways:
 *       (a) non-blocking UDP listener on port 5556 accepts ASCII
 *           "0" / "1" / "2" / "3" datagrams
 *       (b) CLI flags: --scenario <0|1|2|3>, --csv <path> to replay
 *           rows directly from ml/dubai_av_telemetry.csv
 *
 * Scenarios:
 *   0 NORMAL               Jumeirah cruise: lidar ~2 %, soc ~52 C,
 *                          latency ~22 ms
 *   1 SANDSTORM            ramps to lidar ~82 %, glare ~0.78,
 *                          dLidar_dt ~18 %/s over a few seconds
 *   2 THERMAL_THROTTLE_50C ramps to soc ~88 C, dT_dt ~2.5 C/s,
 *                          latency ~95 ms
 *   3 PERCEPTION_FREEZE    stops calling MsgSend() for 1.5 s, which
 *                          trips the supervisor's 250 ms pulse
 *                          watchdog -> MRM_ESTOP, then resumes with
 *                          degraded high-latency perception data
 *
 * Build (QNX SDP 8.0, from qnx/):  make
 *      ./bin/dubai_vehicle_sim [--scenario <0-3>] [--csv <path>]
 *                              [--listen-port <port>] [--duration <s>]
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <sys/dispatch.h>   /* name_open() / name_close() */
#include <sys/neutrino.h>   /* MsgSend() */

#include "telemetry_contract.h"

/* ------------------------------------------------------------------ */
/* Constants                                                           */
/* ------------------------------------------------------------------ */
#define DG_SERVICE_NAME   "desertguard_supervisor"
#define DG_CMD_PORT       5556      /* UDP scenario listener            */
#define DG_TICK_MS        100       /* 10 Hz, matches the contract      */
#define DG_TICK_NS        (100000000L)
#define DG_FREEZE_TICKS   15        /* 1.5 s at 10 Hz                    */
#define DG_RAMP_ALPHA     0.06      /* per-tick approach to target       */
#define LINE_MAX_LEN     4096

static const char *const g_feature_names[TELEMETRY_FEATURE_COUNT] = {
    "lidar_drop_pct",
    "cam_dust_glare",
    "soc_temp_c",
    "perception_latency_ms",
    "imu_drift_deg_s",
    "dT_dt",
    "dLidar_dt",
    "latency_jitter_ms",
};

/* Feature clip bounds, identical to telemetry_contract.h comments. */
static const double g_feat_min[TELEMETRY_FEATURE_COUNT] =
    { 0.0, 0.0, 30.0, 5.0, 0.0, -5.0, -100.0, 0.0 };
static const double g_feat_max[TELEMETRY_FEATURE_COUNT] =
    { 100.0, 1.0, 95.0, 250.0, 5.0, 10.0, 100.0, 100.0 };

/* Per-feature 1-sigma noise added to the ramped state. */
static const double g_feat_noise[TELEMETRY_FEATURE_COUNT] =
    { 0.6, 0.008, 0.10, 0.9, 0.008, 0.04, 0.4, 0.35 };

/*
 * Scenario target profiles (raw + engineered features, contract order):
 *   0 normal cruise, 1 sandstorm, 2 50 C thermal throttle,
 *   3 post-freeze degraded perception.
 */
static const double g_profile[4][TELEMETRY_FEATURE_COUNT] = {
    { 2.0,  0.05, 52.0,  22.0, 0.10, 0.0,  0.0,  1.0 },   /* NORMAL   */
    { 82.0, 0.78, 66.0, 120.0, 0.55, 0.0, 18.0,  4.0 },   /* SANDSTORM*/
    { 6.0,  0.06, 88.0,  95.0, 0.28, 2.5,  0.0,  3.0 },   /* THERMAL  */
    { 30.0, 0.08, 57.0, 205.0, 0.12, 0.0,  2.0, 22.0 },   /* FREEZE   */
};

static const char *const g_scenario_names[4] = {
    "NORMAL (Jumeirah cruise)",
    "SANDSTORM_LIDAR_DROP",
    "THERMAL_THROTTLE_50C",
    "PERCEPTION_FREEZE",
};

static const char *mrm_name(uint8_t action)
{
    switch (action) {
    case MRM_NORMAL:       return "NORMAL";
    case MRM_SPEED_DERATE: return "SPEED_DERATE";
    case MRM_PULLOVER:     return "PULLOVER";
    case MRM_ESTOP:        return "ESTOP";
    default:               return "?";
    }
}

static int mrm_speed_kph(uint8_t action)
{
    switch (action) {
    case MRM_NORMAL:       return 80;
    case MRM_SPEED_DERATE: return 40;
    case MRM_PULLOVER:     return 15;
    default:               return 0;
    }
}

/* ------------------------------------------------------------------ */
/* Sim state                                                           */
/* ------------------------------------------------------------------ */
typedef struct {
    volatile sig_atomic_t running;
    int       coid;          /* connection to the supervisor            */
    int       scenario;     /* 0-3                                     */
    int       freeze_ticks; /* remaining silent ticks (scenario 3)      */
    double    feat[TELEMETRY_FEATURE_COUNT];
    uint32_t  frame_seq;
    uint32_t  last_mrm;     /* last reply mrm_action, for change prints */
    long      ticks;
    long      print_div;    /* status line every 10 ticks (1 Hz)         */
    int       cmd_fd;       /* UDP listener                             */
    /* CSV replay */
    bool      csv_mode;
    FILE     *csv_fp;
    int       csv_col[TELEMETRY_FEATURE_COUNT];
    int       csv_col_seq;
    int       csv_col_vid;
    uint32_t  csv_wraps;
} sim_state_t;

static sim_state_t g;

static void on_sigint(int signo)
{
    (void)signo;
    g.running = 0;
}

/* ------------------------------------------------------------------ */
/* Supervisor connection (name_open with retry loop)                   */
/* ------------------------------------------------------------------ */
static int connect_supervisor(void)
{
    int attempt = 0;

    for (;;) {
        int coid = name_open(DG_SERVICE_NAME, 0);
        if (coid != -1) {
            printf("[ sim ] connected to " DG_SERVICE_NAME
                   " (coid=%d) after %d attempt(s)\n",
                   coid, attempt + 1);
            fflush(stdout);
            return coid;
        }
        attempt++;
        if (attempt % 5 == 1) {
            fprintf(stderr,
                    "[ sim ] waiting for supervisor \"" DG_SERVICE_NAME
                    "\"... (attempt %d)\n",
                    attempt);
        }
        usleep(500 * 1000);
        if (!g.running) {
            return -1;
        }
    }
}

/* ------------------------------------------------------------------ */
/* UDP scenario listener (port 5556)                                   */
/* ------------------------------------------------------------------ */
static int cmd_listener_init(int port)
{
    struct sockaddr_in addr;
    int fd;
    int flags;

    fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd == -1) {
        perror("[ sim ] UDP listener: socket");
        return -1;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == -1) {
        perror("[ sim ] UDP listener: bind");
        close(fd);
        return -1;
    }
    flags = fcntl(fd, F_GETFL);
    if (flags != -1) {
        (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK); /* non-blocking */
    }
    return fd;
}

static void apply_scenario(int scenario, const char *source)
{
    if (scenario < 0 || scenario > 3) {
        return;
    }

    g.scenario = scenario;
    g.csv_mode = false; /* a live scenario switch leaves CSV replay mode */

    if (scenario == 3) {
        g.freeze_ticks = DG_FREEZE_TICKS;
        printf("[ sim ] scenario %d %s (%s): going silent for %.1f s "
               "-- supervisor watchdog (250 ms) will trip\n",
               scenario, g_scenario_names[3], source,
               DG_FREEZE_TICKS * (double)DG_TICK_MS / 1000.0);
    } else {
        printf("[ sim ] scenario %d %s (%s): ramping "
               "lidar %.0f%%->%.0f%%, soc %.0f->%.0f C, "
               "latency %.0f->%.0f ms\n",
               scenario, g_scenario_names[scenario], source,
               g.feat[0], g_profile[scenario][0],
               g.feat[2], g_profile[scenario][2],
               g.feat[3], g_profile[scenario][3]);
    }
    fflush(stdout);
}

static void drain_udp_cmds(void)
{
    char buf[32];

    for (;;) {
        ssize_t n = recvfrom(g.cmd_fd, buf, sizeof(buf) - 1, 0, NULL, NULL);
        if (n <= 0) {
            return; /* EAGAIN or shutdown */
        }
        buf[n] = '\0';
        if (buf[0] >= '0' && buf[0] <= '3') {
            apply_scenario(buf[0] - '0', "UDP cmd");
        } else {
            printf("[ sim ] ignored UDP command '%s'\n", buf);
        }
    }
}

/* ------------------------------------------------------------------ */
/* CSV replay (ml/dubai_av_telemetry.csv)                              */
/* ------------------------------------------------------------------ */
static int csv_open(const char *path)
{
    char header[LINE_MAX_LEN];
    const char *tok;
    char *save;
    unsigned col;
    unsigned f;
    int idx;

    g.csv_fp = fopen(path, "r");
    if (g.csv_fp == NULL) {
        return -1;
    }
    if (fgets(header, sizeof(header), g.csv_fp) == NULL) {
        fclose(g.csv_fp);
        g.csv_fp = NULL;
        return -1;
    }

    for (col = 0; col < TELEMETRY_FEATURE_COUNT; ++col) {
        g.csv_col[col] = -1;
    }
    g.csv_col_seq = -1;
    g.csv_col_vid = -1;

    idx = 0;
    for (tok = strtok_r(header, ",\r\n", &save); tok != NULL;
         tok = strtok_r(NULL, ",\r\n", &save), ++idx) {
        for (f = 0; f < TELEMETRY_FEATURE_COUNT; ++f) {
            if (strcmp(tok, g_feature_names[f]) == 0) {
                g.csv_col[f] = idx;
            }
        }
        if (strcmp(tok, "frame_seq") == 0) {
            g.csv_col_seq = idx;
        }
        if (strcmp(tok, "vehicle_id") == 0) {
            g.csv_col_vid = idx;
        }
    }

    for (col = 0; col < TELEMETRY_FEATURE_COUNT; ++col) {
        if (g.csv_col[col] == -1) {
            fprintf(stderr, "[ sim ] CSV: missing column %s in %s\n",
                    g_feature_names[col], path);
            fclose(g.csv_fp);
            g.csv_fp = NULL;
            return -1;
        }
    }
    return 0;
}

/*
 * Read the next CSV row into g.feat (and optionally frame_seq /
 * vehicle_id). Wraps to the header again on EOF so a demo can run
 * indefinitely. Returns 0 on success, -1 on parse failure (skip row).
 */
#define CSV_MAX_COLS 64

static int csv_next_row(uint32_t *frame_seq, uint32_t *vehicle_id)
{
    char line[LINE_MAX_LEN];
    char *save;
    char *tok;
    double values[CSV_MAX_COLS];
    int nvalues;
    unsigned col;

    for (;;) {
        if (fgets(line, sizeof(line), g.csv_fp) == NULL) {
            /* EOF: loop back to the header and keep replaying. */
            rewind(g.csv_fp);
            if (fgets(line, sizeof(line), g.csv_fp) == NULL) {
                return -1;
            }
            g.csv_wraps++;
            printf("[ sim ] CSV replay wrapped to row 0 (#%u)\n",
                   (unsigned)g.csv_wraps);
            fflush(stdout);
            if (fgets(line, sizeof(line), g.csv_fp) == NULL) {
                return -1;
            }
        }

        nvalues = 0;
        tok = strtok_r(line, ",\r\n", &save);
        while (tok != NULL && nvalues < CSV_MAX_COLS) {
            values[nvalues++] = strtod(tok, NULL);
            tok = strtok_r(NULL, ",\r\n", &save);
        }
        if (nvalues <= g.csv_col[TELEMETRY_FEATURE_COUNT - 1]) {
            continue; /* short row: skip */
        }

        for (col = 0; col < TELEMETRY_FEATURE_COUNT; ++col) {
            g.feat[col] = values[g.csv_col[col]];
        }
        if (g.csv_col_seq >= 0 && g.csv_col_seq < nvalues) {
            *frame_seq = (uint32_t)values[g.csv_col_seq];
        }
        if (g.csv_col_vid >= 0 && g.csv_col_vid < nvalues) {
            *vehicle_id = (uint32_t)values[g.csv_col_vid];
        }
        return 0;
    }
}

/* ------------------------------------------------------------------ */
/* Frame construction and the 10 Hz loop                               */
/* ------------------------------------------------------------------ */
static double clip(double v, double lo, double hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

/* Advance the synthetic state toward the scenario target. */
static void ramp_state(void)
{
    unsigned int i;
    unsigned int seed = 12345u; /* tiny deterministic jitter source */
    double noise;

    for (i = 0; i < TELEMETRY_FEATURE_COUNT; ++i) {
        seed = seed * 1103515245u + 12345u;
        noise = ((double)((seed >> 16) & 0x7FFFu) / 16383.5 - 1.0) *
                g_feat_noise[i];
        g.feat[i] += (g_profile[g.scenario][i] - g.feat[i]) *
                     DG_RAMP_ALPHA;
        g.feat[i] = clip(g.feat[i] + noise, g_feat_min[i], g_feat_max[i]);
    }
}

static void build_frame(sensor_frame_t *frame, uint32_t vehicle_id)
{
    struct timespec now;

    memset(frame, 0, sizeof(*frame));
    clock_gettime(CLOCK_REALTIME, &now);

    frame->magic = TELEMETRY_CONTRACT_MAGIC;
    frame->version = TELEMETRY_CONTRACT_VERSION;
    frame->feature_count = TELEMETRY_FEATURE_COUNT;
    frame->timestamp_ns = (uint64_t)now.tv_sec * 1000000000ULL +
                          (uint64_t)now.tv_nsec;
    frame->vehicle_id = vehicle_id;
    frame->frame_seq = g.frame_seq;
    frame->sensor_valid = TELEMETRY_VALID_LIDAR | TELEMETRY_VALID_CAMERA |
                          TELEMETRY_VALID_THERMAL | TELEMETRY_VALID_IMU;

    /* Feature order matches telemetry_contract.h exactly. */
    frame->lidar_drop_pct = (float)clip(g.feat[0], 0.0, 100.0);
    frame->cam_dust_glare = (float)clip(g.feat[1], 0.0, 1.0);
    frame->soc_temp_c = (float)clip(g.feat[2], 30.0, 95.0);
    frame->perception_latency_ms = (float)clip(g.feat[3], 5.0, 250.0);
    frame->imu_drift_deg_s = (float)clip(g.feat[4], 0.0, 5.0);
    frame->dT_dt = (float)clip(g.feat[5], g_feat_min[5], g_feat_max[5]);
    frame->dLidar_dt = (float)clip(g.feat[6], g_feat_min[6], g_feat_max[6]);
    frame->latency_jitter_ms =
        (float)clip(g.feat[7], g_feat_min[7], g_feat_max[7]);
}

static void print_reply(const safety_reply_t *reply, double t_s)
{
    const char *top =
        (reply->top_driver_idx >= 0 &&
         reply->top_driver_idx < (int8_t)TELEMETRY_FEATURE_COUNT)
            ? g_feature_names[reply->top_driver_idx]
            : "NONE";
    const char *nm = mrm_name(reply->mrm_action);

    printf("[ sim ] t=%7.2fs seq=%5u risk=%.3f mrm=%s(%d) spd=%2d "
           "root=%d conf=%.2f top=%-19s c_us=%u\n",
           t_s, (unsigned)reply->frame_seq, (double)reply->risk_score,
           nm, (int)reply->mrm_action,
           mrm_speed_kph(reply->mrm_action),
           (int)reply->root_cause, (double)reply->confidence,
           top, (unsigned)reply->compute_us);
}

/* ------------------------------------------------------------------ */
/* CLI                                                                 */
/* ------------------------------------------------------------------ */
static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [--scenario <0-3>] [--csv <path>] "
        "[--listen-port <port>] [--duration <s>] [--help]\n"
        "  --scenario      initial scenario (0 NORMAL, 1 SANDSTORM,\n"
        "                  2 THERMAL_50C, 3 PERCEPTION_FREEZE), default 0\n"
        "  --csv           replay feature rows from a\n"
        "                  dubai_av_telemetry.csv instead of synthesizing\n"
        "  --listen-port   UDP scenario port, default %d\n"
        "  --duration      stop after <s> seconds (0 = run forever)\n"
        "  Live switches: UDP \"0\"/\"1\"/\"2\"/\"3\" to %d\n",
        prog, DG_CMD_PORT, DG_CMD_PORT);
}

int main(int argc, char *argv[])
{
    const char *csv_path = NULL;
    long duration_s = 0;
    int listen_port = DG_CMD_PORT;
    int initial_scenario = 0;
    sensor_frame_t frame;
    safety_reply_t reply;
    struct timespec next;
    uint32_t vehicle_id = 1;
    long frames_sent = 0;
    long ticks_max;
    int i;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--scenario") == 0 && i + 1 < argc) {
            initial_scenario = atoi(argv[++i]);
            if (initial_scenario < 0 || initial_scenario > 3) {
                fprintf(stderr, "[ sim ] --scenario must be 0-3\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (strcmp(argv[i], "--listen-port") == 0 && i + 1 < argc) {
            listen_port = atoi(argv[++i]);
            if (listen_port <= 0 || listen_port > 65535) {
                fprintf(stderr, "[ sim ] bad --listen-port\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            duration_s = atol(argv[++i]);
            if (duration_s < 0) {
                duration_s = 0;
            }
        } else if (strcmp(argv[i], "--help") == 0 ||
                   strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "[ sim ] unknown arg: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    g.running = 1;
    g.scenario = initial_scenario;
    g.coid = -1;
    g.last_mrm = (uint32_t)-1;
    g.print_div = 10; /* one compact line per second */
    memcpy(g.feat, g_profile[0], sizeof(g.feat)); /* start nominal */

    if (csv_path != NULL) {
        if (csv_open(csv_path) == -1) {
            fprintf(stderr, "[ sim ] cannot open CSV %s: %s\n",
                    csv_path, strerror(errno));
            return 1;
        }
        g.csv_mode = true;
        printf("[ sim ] CSV replay mode: %s (10 Hz, auto-wrap)\n",
               csv_path);
    } else if (initial_scenario == 3) {
        g.freeze_ticks = DG_FREEZE_TICKS; /* freeze immediately */
    }

    signal(SIGINT, on_sigint);

    g.cmd_fd = cmd_listener_init(listen_port);
    if (g.cmd_fd == -1) {
        fprintf(stderr, "[ sim ] continuing without UDP scenario port\n");
    } else {
        printf("[ sim ] UDP scenario listener on port %d "
               "(send ASCII \"0\"-\"3\")\n", listen_port);
    }

    printf("[ sim ] DesertGuard-QNX dubai_vehicle_sim: scenario %d (%s)\n",
           g.scenario, g_scenario_names[g.scenario]);
    fflush(stdout);

    g.coid = connect_supervisor();
    if (g.coid == -1) {
        return 1;
    }

    /* Drift-free 10 Hz scheduling: absolute sleeps on CLOCK_MONOTONIC. */
    clock_gettime(CLOCK_MONOTONIC, &next);
    ticks_max = (duration_s > 0) ? duration_s * 1000L / DG_TICK_MS : -1;

    while (g.running) {
        int rc;

        g.ticks++; /* loop iterations, incl. freeze ticks */

        next.tv_nsec += DG_TICK_NS;
        if (next.tv_nsec >= 1000000000L) {
            next.tv_sec += 1;
            next.tv_nsec -= 1000000000L;
        }

        if (g.cmd_fd != -1) {
            drain_udp_cmds();
        }

        if (ticks_max > 0 && g.ticks >= ticks_max) {
            break;
        }

        if (g.freeze_ticks > 0) {
            /* Scenario 3: deliberately stop calling MsgSend(). */
            g.freeze_ticks--;
            if (g.freeze_ticks == 0) {
                printf("[ sim ] freeze over: resuming 10 Hz frames "
                       "with degraded perception data\n");
                fflush(stdout);
            }
        } else {
            if (g.csv_mode) {
                uint32_t seq = g.frame_seq;
                uint32_t vid = vehicle_id;
                if (csv_next_row(&seq, &vid) == 0) {
                    g.frame_seq = seq;
                    vehicle_id = vid;
                } else {
                    fprintf(stderr, "[ sim ] CSV parse failed; "
                            "stopping replay\n");
                    break;
                }
            } else {
                ramp_state();
                g.frame_seq++;
            }

            build_frame(&frame, vehicle_id);
            rc = MsgSend(g.coid, &frame, sizeof(frame),
                         &reply, sizeof(reply));
            if (rc == 0 &&
                reply.magic == TELEMETRY_CONTRACT_MAGIC &&
                reply.version == TELEMETRY_CONTRACT_VERSION) {
                frames_sent++;
                if (reply.mrm_action != g.last_mrm ||
                    (g.ticks % g.print_div) == 0) {
                    double t = (double)(g.ticks * DG_TICK_MS) / 1000.0;
                    print_reply(&reply, t);
                    g.last_mrm = reply.mrm_action;
                    fflush(stdout);
                }
            } else if (rc == -1 && errno == EBADMSG) {
                fprintf(stderr,
                        "[ sim ] frame #%u rejected by supervisor "
                        "(EBADMSG)\n",
                        (unsigned)frame.frame_seq);
            } else {
                fprintf(stderr,
                        "[ sim ] MsgSend failed: %s -- reconnecting\n",
                        strerror(errno));
                name_close(g.coid);
                g.coid = connect_supervisor();
                if (g.coid == -1) {
                    break;
                }
            }
        }

        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
    }

    printf("[ sim ] stopping after %.1f s, %ld frames sent\n",
           (double)(g.ticks * DG_TICK_MS) / 1000.0, frames_sent);
    if (g.coid != -1) {
        name_close(g.coid);
    }
    if (g.csv_fp != NULL) {
        fclose(g.csv_fp);
    }
    if (g.cmd_fd != -1) {
        close(g.cmd_fd);
    }
    return 0;
}
