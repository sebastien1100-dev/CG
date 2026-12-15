// Mad Pod Racing - Gold+ bot: full physics simulation + evolutionary search.
#pragma GCC optimize("O3,inline")
#include <bits/stdc++.h>
using namespace std;
using namespace std::chrono;

static const double PI = 3.14159265358979323846;
static const int DEPTH = 8;
static const int SHIELD = -1, BOOSTV = -2;
int MAXT = 200;
bool SHIELDMODEL = true;
int GA_POP = 16;
double INTER = 0;
bool HSEED = true, MSEED = false;
double ROBUST = 0.084, HOFF = 0;
int STK = 0; double STKR = 1.0;
double BMODEL = 0; int STKM = 0;
int urgPod = -1; bool URGSEL = false;
bool OSR2 = false; bool OSRCH = true; double OSW = 0.441, OSF = 0.035;
bool ADAPT = false; double W3[3] = {0.7, 0.3, 0.0}; double errM[3] = {250, 300, 350}; double AFLOOR = 0.3, AEMA = 0.1, ATEMP = 40, ACLR = 1100;
int ASK = 0; double ASW = 3; bool assistOn = false;
bool DRIFT3 = false;
int ICPT = 0; double IC_SPD = 550, IC_MARG = 1; double icx = 0, icy = 0; bool icOn = false;
bool FINFIX = true;
bool CONT = true; double FINB = 100000;
bool URGSUM = false;
bool ORACE = true;
int OR_IT = 200;
double OR_ANG = 50;
bool FULLDBG = false;
double HR_LEAD = 5, HR_ANG = 60, HR_PRE = 3, HR_PR = 550;
bool HR_COS = false;
double HMT = 0.7, HM_SW = 3000, HM_PARK = 0, HM_LEAD = 4;  // thrust factor of the predicted opponent blocker  // max thrust (200 in Legend, 100 below)

struct Pod {
    double x, y, vx, vy, ang;  // ang in degrees
    int ncp, passed, shieldCd, timeout;
    bool shieldOn;
    bool hit = false;  // collided during the current simulation
};

int laps, ncpN, totalCps;
double cpx[8], cpy[8];

static inline uint32_t rng() {
    static uint32_t s = 2463534242u;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}
static inline double rnd01() { return (rng() & 0xFFFFFF) / double(0x1000000); }

struct State {
    Pod p[4];
    int boost[2];
};

// collision time between moving points with relative pos d and rel vel v, radius r; within [0,lim]
static inline double colTime(double dx, double dy, double dvx, double dvy, double r2, double lim) {
    double a = dvx * dvx + dvy * dvy;
    double c = dx * dx + dy * dy - r2;
    if (c <= 0) {
        // already overlapping: collide now if approaching
        if (dx * dvx + dy * dvy < 0) return 0;
        return -1;
    }
    if (a < 1e-9) return -1;
    double b = 2 * (dx * dvx + dy * dvy);
    if (b >= 0) return -1;
    double disc = b * b - 4 * a * c;
    if (disc < 0) return -1;
    double t = (-b - sqrt(disc)) / (2 * a);
    if (t < 0 || t > lim) return -1;
    return t;
}

static inline void bounce(Pod &a, Pod &b) {
    double m1 = a.shieldOn ? 10 : 1, m2 = b.shieldOn ? 10 : 1;
    double mcoeff = (m1 + m2) / (m1 * m2);
    double nx = a.x - b.x, ny = a.y - b.y;
    double nn = nx * nx + ny * ny;
    if (nn < 1) nn = 1;
    double dvx = a.vx - b.vx, dvy = a.vy - b.vy;
    double prod = nx * dvx + ny * dvy;
    double fx = nx * prod / (nn * mcoeff), fy = ny * prod / (nn * mcoeff);
    a.vx -= fx / m1; a.vy -= fy / m1; b.vx += fx / m2; b.vy += fy / m2;
    double imp = sqrt(fx * fx + fy * fy);
    if (imp > 0 && imp < 120) { fx *= 120 / imp; fy *= 120 / imp; }
    a.vx -= fx / m1; a.vy -= fy / m1; b.vx += fx / m2; b.vy += fy / m2;
}

// apply rotation (delta degrees) and thrust code to pod; team boost counter
static inline void applyMove(Pod &p, double rot, int thr, int &boost) {
    p.ang += rot;
    if (p.ang >= 360) p.ang -= 360; else if (p.ang < 0) p.ang += 360;
    p.shieldOn = false;
    if (thr == SHIELD) { p.shieldOn = true; p.shieldCd = 3; return; }
    if (p.shieldCd > 0) { p.shieldCd--; return; }
    double t = thr;
    if (thr == BOOSTV) { if (boost > 0) { boost--; t = 650; } else t = MAXT; }
    double r = p.ang * (PI / 180), sn, cs;
    sincos(r, &sn, &cs);
    p.vx += cs * t;
    p.vy += sn * t;
}

// move all 4 pods one full turn with collisions; returns nothing
static void movePods(State &s) {
    double t = 0;
    int lastA = -1, lastB = -1;
    for (int guard = 0; guard < 20; guard++) {
        double best = 2; int ba = -1, bb = -1;  // bb: 0..3 pod, 4 = checkpoint
        double lim = 1 - t;
        for (int i = 0; i < 4; i++) {
            Pod &a = s.p[i];
            for (int j = i + 1; j < 4; j++) {
                if (i == lastA && j == lastB) continue;
                Pod &b = s.p[j];
                double ct = colTime(a.x - b.x, a.y - b.y, a.vx - b.vx, a.vy - b.vy, 640000.0, lim);
                if (ct >= 0 && ct < best) { best = ct; ba = i; bb = j; }
            }
            int c = a.ncp;
            double ct = colTime(a.x - cpx[c], a.y - cpy[c], a.vx, a.vy, 600.0 * 600.0 - 1, lim);
            if (ct >= 0 && ct < best) { best = ct; ba = i; bb = 4; }
        }
        if (ba < 0) {
            for (int i = 0; i < 4; i++) { s.p[i].x += s.p[i].vx * lim; s.p[i].y += s.p[i].vy * lim; }
            break;
        }
        for (int i = 0; i < 4; i++) { s.p[i].x += s.p[i].vx * best; s.p[i].y += s.p[i].vy * best; }
        t += best;
        if (bb == 4) {
            Pod &a = s.p[ba];
            a.ncp = (a.ncp + 1) % ncpN; a.passed++; a.timeout = 100;
            // team timeout reset for partner too
            s.p[ba ^ 1].timeout = 100;
            lastA = -1; lastB = -1;
        } else {
            bounce(s.p[ba], s.p[bb]);
            s.p[ba].hit = s.p[bb].hit = true;
            lastA = ba; lastB = bb;
        }
    }
    for (int i = 0; i < 4; i++) {
        Pod &a = s.p[i];
        a.x = round(a.x); a.y = round(a.y);
        a.vx = trunc(a.vx * 0.85); a.vy = trunc(a.vy * 0.85);
        a.timeout--;
    }
}

static inline double dist(double ax, double ay, double bx, double by) { return sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by)); }

static inline double progress(const Pod &p) {
    if (p.passed >= totalCps) return CONT ? p.passed * 50000.0 + FINB : 1e7;
    return p.passed * 50000.0 - dist(p.x, p.y, cpx[p.ncp], cpy[p.ncp]);
}

static inline double normAng(double a) { while (a > 180) a -= 360; while (a < -180) a += 360; return a; }

// heuristic racer move toward a point (used for opponent prediction)
static inline void heurMove(const Pod &p, double &rot, int &thr) {
    int c = p.ncp;
    double tx = cpx[c] - HR_LEAD * p.vx, ty = cpy[c] - HR_LEAD * p.vy;
    if (HR_PRE > 0) {
        // early turn: when the pod will drift into the checkpoint, aim at the next one
        double fx = p.x + p.vx * HR_PRE, fy = p.y + p.vy * HR_PRE;
        if ((fx - cpx[c]) * (fx - cpx[c]) + (fy - cpy[c]) * (fy - cpy[c]) < HR_PR * HR_PR) {
            int c2 = (c + 1) % ncpN;
            tx = cpx[c2] - HR_LEAD * p.vx; ty = cpy[c2] - HR_LEAD * p.vy;
        }
    }
    double want = atan2(ty - p.y, tx - p.x) * 180 / PI;
    double da = normAng(want - p.ang);
    rot = max(-18.0, min(18.0, da));
    double rest = fabs(da) - fabs(rot);
    if (HR_COS) thr = rest > HR_ANG ? 0 : (int)(MAXT * max(0.0, cos(rest * PI / 180 * 90 / HR_ANG)));
    else thr = rest > HR_ANG ? 0 : MAXT;
}

// heuristic hunter (opponent blocker model): go to the target racer's next checkpoint, or ram it
int HM2 = 1;  // opponent blocker model fitted on real ranked games
int HM2ME = 0;  // also seed our own blocker with it
static inline void hunterMove(const State &s, int idx, const Pod &tgt, double &rot, int &thr) {
    const Pod &p = s.p[idx];
    if (HM2 && (idx >= 2 || HM2ME)) {
        int c = tgt.ncp;
        double dT = dist(tgt.x, tgt.y, cpx[c], cpy[c]), dH = dist(p.x, p.y, cpx[c], cpy[c]);
        double dR = dist(p.x, p.y, tgt.x, tgt.y);
        double tx, ty, tt;
        if (dH < dT && dR >= 4000) { tx = cpx[c] + (tgt.x - cpx[c]) * 0.4; ty = cpy[c] + (tgt.y - cpy[c]) * 0.4; tt = 100; }
        else { double L = dH < dT ? 2 : 4; tx = tgt.x + tgt.vx * L; ty = tgt.y + tgt.vy * L; tt = 180; }
        tx -= 2 * p.vx; ty -= 2 * p.vy;
        double want = atan2(ty - p.y, tx - p.x) * 180 / PI;
        double da = normAng(want - p.ang);
        rot = max(-18.0, min(18.0, da));
        if (fabs(da) - fabs(rot) > 60) tt *= 0.5;
        thr = (int)(tt * MAXT / 200);
        if (SHIELDMODEL) {
            double nx = p.x + p.vx - tgt.x - tgt.vx, ny = p.y + p.vy - tgt.y - tgt.vy;
            if (nx * nx + ny * ny < 600.0 * 600.0 && p.shieldCd == 0) thr = SHIELD;
        }
        return;
    }
    int c = tgt.ncp;
    double tx, ty;
    double dT = dist(tgt.x, tgt.y, cpx[c], cpy[c]), dH = dist(p.x, p.y, cpx[c], cpy[c]);
    if (dH < dT && dist(p.x, p.y, tgt.x, tgt.y) > HM_SW) {
        tx = cpx[c]; ty = cpy[c];
        if (HM_PARK > 0 && dT > 1) { tx += (tgt.x - cpx[c]) / dT * HM_PARK; ty += (tgt.y - cpy[c]) / dT * HM_PARK; }
    }
    else { tx = tgt.x + tgt.vx * HM_LEAD; ty = tgt.y + tgt.vy * HM_LEAD; }
    tx -= 2 * p.vx; ty -= 2 * p.vy;
    double want = atan2(ty - p.y, tx - p.x) * 180 / PI;
    double da = normAng(want - p.ang);
    rot = max(-18.0, min(18.0, da));
    thr = fabs(da) > 90 ? MAXT / 5 : (int)(MAXT * HMT);
    // predicted ram: shield when about to hit the target
    if (SHIELDMODEL) {
        double nx = p.x + p.vx - tgt.x - tgt.vx, ny = p.y + p.vy - tgt.y - tgt.vy;
        if (nx * nx + ny * ny < 850.0 * 850.0 && p.shieldCd == 0) thr = SHIELD;
    }
}

struct Sol {
    double rot[2][DEPTH];
    int thr[2][DEPTH];
    double score;
};

// my previous plan (shifted), used as my pods' moves inside the opponent search
double myRot[2][DEPTH];
int myThr[2][DEPTH];
bool myPlanned = false;
// predicted opponent plan (from opponent search), indexed by turn
double oppRot[2][DEPTH];
int oppThr[2][DEPTH];
const int MAXSTY = 3;
bool BSEED = false, SSEED = false;
int EXT = 0; double EXTW = 5;
int NSTY = 1, curStyle = 0, oppStyle = 0; double OSFS = 0.15;
double oppRotS[MAXSTY][2][DEPTH]; int oppThrS[MAXSTY][2][DEPTH];
bool oppPlanned = false;
double orRot[DEPTH]; int orThr[DEPTH]; bool orPlanned = false;

int racerIdx, oppRacerIdx;
double HYST = 1500;
double URG = 37.086, URGW = 1.898;
bool USEOPP = false;
double P[8] = {8.148, 3.176, 1.441, 1.672, 2.112, 0.067, 1, 0};
State cur;
int turnNo = 0;

double evaluate(const State &s, bool mine) {
    // mine: evaluate from team 0 perspective (pods 0,1) vs pods 2,3
    int a0 = mine ? 0 : 2, b0 = mine ? 2 : 0;
    const Pod *me[2] = {&s.p[a0], &s.p[a0 + 1]};
    const Pod *op[2] = {&s.p[b0], &s.p[b0 + 1]};
    double pm0 = progress(*me[0]), pm1 = progress(*me[1]);
    double po0 = progress(*op[0]), po1 = progress(*op[1]);
    if (!CONT) {
        if (max(pm0, pm1) >= 1e7) return 1e12;
        if (max(po0, po1) >= 1e7) return -1e12;
    }
    int myTo = min(me[0]->timeout, me[1]->timeout);
    (void)myTo;
    if (me[0]->timeout <= 0 && me[1]->timeout <= 0) return CONT ? -1e9 : -1e12;
    if (!mine && P[7] > 0) {
        // pure race evaluation for opponent racer prediction
        const Pod &r = *me[oppRacerIdx];
        double want = atan2(cpy[r.ncp] - r.y, cpx[r.ncp] - r.x) * 180 / PI;
        return progress(r) * 10 - fabs(normAng(want - r.ang)) * P[1];
    }
    int ri = mine ? racerIdx : oppRacerIdx;
    int oi = mine ? oppRacerIdx : racerIdx;
    const Pod &racer = *me[ri], &hunter = *me[1 - ri];
    const Pod &orac = *op[oi];
    double score = (progress(racer) - progress(orac)) * P[0];
    // racer facing next checkpoint (helps after cp passage)
    {
        double want = atan2(cpy[racer.ncp] - racer.y, cpx[racer.ncp] - racer.x) * 180 / PI;
        score -= fabs(normAng(want - racer.ang)) * P[1];
    }
    if (!mine && oppStyle == 1) {
        // parker: sit ~1200 in front of our racer's next checkpoint, facing our racer
        int c = orac.ncp;
        double dO = dist(orac.x, orac.y, cpx[c], cpy[c]);
        double gx = cpx[c], gy = cpy[c];
        if (dO > 1) { gx += (orac.x - cpx[c]) / dO * min(1200.0, dO * 0.5); gy += (orac.y - cpy[c]) / dO * min(1200.0, dO * 0.5); }
        score -= dist(hunter.x, hunter.y, gx, gy) * P[2] * 2;
        double want = atan2(orac.y - hunter.y, orac.x - hunter.x) * 180 / PI;
        score -= fabs(normAng(want - hunter.ang)) * P[3];
    } else if (!mine && oppStyle == 2) {
        // rammer: chase our racer
        score -= dist(hunter.x, hunter.y, orac.x, orac.y) * (P[2] + P[4]);
        double want = atan2(orac.y - hunter.y, orac.x - hunter.x) * 180 / PI;
        score -= fabs(normAng(want - hunter.ang)) * P[3];
    } else
    // hunter: get between opponent racer and its next checkpoint (one ahead if opp is close)
    {
        int c = orac.ncp;
        double dO = dist(orac.x, orac.y, cpx[c], cpy[c]);
        double dH = dist(hunter.x, hunter.y, cpx[c], cpy[c]);
        if (dH > dO + 600) c = (c + 1) % ncpN;  // can't make it in time: go to the next one
        double gx = cpx[c], gy = cpy[c];
        if (HOFF > 0 && c == orac.ncp && dO > 1) {
            double off = min(dO * 0.5, HOFF);
            gx += (orac.x - cpx[c]) / dO * off; gy += (orac.y - cpy[c]) / dO * off;
        }
        if (assistOn && mine) {
            // our racer is stuck behind their blocker: go knock it away from our racer's checkpoint
            const Pod &ob = *op[1 - oi];
            score -= dist(hunter.x, hunter.y, ob.x, ob.y) * (P[2] + P[4]);
            double want = atan2(ob.y - hunter.y, ob.x - hunter.x) * 180 / PI;
            score -= fabs(normAng(want - hunter.ang)) * P[3];
            score += min(4000.0, dist(ob.x, ob.y, cpx[racer.ncp], cpy[racer.ncp])) * ASW;
        } else {
        if (mine && icOn) { gx = icx; gy = icy; }
        double dh = dist(hunter.x, hunter.y, gx, gy);
        score -= dh * P[2];
        // face opponent racer
        double want = atan2(orac.y - hunter.y, orac.x - hunter.x) * 180 / PI;
        score -= fabs(normAng(want - hunter.ang)) * P[3];
        // being close to opponent racer is good
        double dr = dist(hunter.x, hunter.y, orac.x, orac.y);
        score -= dr * P[4];
        }
    }
    // small bonus for hunter not falling hopelessly behind on progress (timeout safety)
    score += progress(hunter) * P[5];
    // timeout urgency: as the team's 100-turn checkpoint timer runs low, push whichever pod is closest to passing
    if (URG <= 0) {
        int to = min(me[0]->timeout, me[1]->timeout);
        if (to < 40) score += max(progress(*me[0]), progress(*me[1])) * (40 - to) * 0.5;
    } else {
        // team timeout: any pod passing any checkpoint resets it, so push whichever pod is closest
        int to0 = min(cur.p[a0].timeout, cur.p[a0 + 1].timeout);
        if (to0 < URG) {
            double frac = (URG - to0) / URG;
            int gain = me[0]->passed + me[1]->passed - cur.p[a0].passed - cur.p[a0 + 1].passed;
            if (gain > 0) score += 2e6 * frac;
            else {
                double d0 = dist(me[0]->x, me[0]->y, cpx[me[0]->ncp], cpy[me[0]->ncp]);
                double d1 = dist(me[1]->x, me[1]->y, cpx[me[1]->ncp], cpy[me[1]->ncp]);
                double du = URGSUM ? d0 + d1 : min(d0, d1);
                if (urgPod >= 0 && mine) du = urgPod == 0 ? d0 : d1;
                score -= du * P[0] * URGW * frac;
            }
        }
    }
    return score;
}

// simulate solution for team (mine=true: my pods controlled by sol, opp by plan/heuristic)
double simulate1(const Sol &sol, bool mine);
double simulate(const Sol &sol, bool mine) {
    if (OSRCH && mine && oppPlanned) {
        // mix: fixed blocker models (aggressive / passive) plus the searched opponent plan
        oppPlanned = false;
        double save = P[6];
        P[6] = 1; double a = simulate1(sol, mine);
        P[6] = 0; double b = simulate1(sol, mine);
        P[6] = save;
        oppPlanned = true;
        double c = 0;
        for (int st = 0; st < NSTY; st++) { curStyle = st; c += simulate1(sol, mine); }
        curStyle = 0;
        c /= NSTY;
        return (1 - OSW) * (a * (1 - ROBUST) + b * ROBUST) + OSW * c;
    }
    if (ADAPT && mine) {
        double save = P[6], v = 0;
        P[6] = 1; v += W3[0] * simulate1(sol, mine);
        if (W3[1] > 0.02) { P[6] = 0; v += W3[1] * simulate1(sol, mine); }
        if (W3[2] > 0.02) { P[6] = -1; v += W3[2] * simulate1(sol, mine); }
        P[6] = save;
        return v;
    }
    if (!(ROBUST > 0 && mine)) return simulate1(sol, mine);
    double a = simulate1(sol, mine);
    double save = P[6]; P[6] = BMODEL;
    double b = simulate1(sol, mine);
    if (!DRIFT3) { P[6] = save; return a * (1 - ROBUST) + b * ROBUST; }
    P[6] = -1;
    double c = simulate1(sol, mine);
    P[6] = save;
    return a * (1 - 2 * ROBUST) + (b + c) * ROBUST;
}
double simulate1(const Sol &sol, bool mine) {
    State s = cur;
    for (int k = 0; k < 4; k++) s.p[k].hit = false;
    double acc = 0;
    for (int d = 0; d < DEPTH; d++) {
        for (int k = 0; k < 2; k++) {
            int idx = mine ? k : 2 + k;
            applyMove(s.p[idx], sol.rot[k][d], sol.thr[k][d], s.boost[mine ? 0 : 1]);
        }
        for (int k = 0; k < 2; k++) {
            int idx = mine ? 2 + k : k;
            double r; int t;
            if (!mine && myPlanned) { r = myRot[k][d]; t = myThr[k][d]; }
            else if (mine && oppPlanned && (P[7] <= 0 || k == oppRacerIdx)) { if (curStyle) { r = oppRotS[curStyle][k][d]; t = oppThrS[curStyle][k][d]; } else { r = oppRot[k][d]; t = oppThr[k][d]; } }
            else if (mine && orPlanned && k == oppRacerIdx && !s.p[idx].hit) { r = orRot[d]; t = orThr[d]; }
            else if (P[6] > 0 && mine && k != oppRacerIdx) hunterMove(s, idx, s.p[racerIdx], r, t);
            else if (P[6] < 0 && mine && k != oppRacerIdx) { r = 0; t = 0; }
            else heurMove(s.p[idx], r, t);
            applyMove(s.p[idx], r, t, s.boost[mine ? 1 : 0]);
        }
        movePods(s);
        if (INTER > 0 && mine) acc += INTER * (progress(s.p[racerIdx]) - progress(s.p[2 + oppRacerIdx]));
        if (s.p[0].passed >= totalCps || s.p[1].passed >= totalCps || s.p[2].passed >= totalCps || s.p[3].passed >= totalCps) {
            // race over: the final standing holds for the rest of the horizon (else finishing early loses reward)
            if (INTER > 0 && mine && FINFIX) acc += INTER * (DEPTH - 1 - d) * (progress(s.p[racerIdx]) - progress(s.p[2 + oppRacerIdx]));
            break;
        }
    }
    double base = evaluate(s, mine) + acc;
    if (EXT > 0 && mine) {
        double pr0 = progress(s.p[racerIdx]), po0 = progress(s.p[2 + oppRacerIdx]);
        // horizon extension: a few more turns of simple piloting, so plans that end well placed score better
        for (int e = 0; e < EXT; e++) {
            if (s.p[0].passed >= totalCps || s.p[1].passed >= totalCps || s.p[2].passed >= totalCps || s.p[3].passed >= totalCps) break;
            for (int k = 0; k < 4; k++) {
                double r; int t;
                if (k < 2) {
                    if (k == racerIdx) heurMove(s.p[k], r, t);
                    else hunterMove(s, k, s.p[2 + oppRacerIdx], r, t);
                } else {
                    int kk = k - 2;
                    if (kk != oppRacerIdx && (P[6] > 0 || (oppPlanned && curStyle != 0))) hunterMove(s, k, s.p[racerIdx], r, t);
                    else if (kk != oppRacerIdx && P[6] < 0) { r = 0; t = 0; }
                    else heurMove(s.p[k], r, t);
                }
                if (t == SHIELD) t = MAXT;
                applyMove(s.p[k], r, t, s.boost[k / 2]);
            }
            movePods(s);
        }
        base += EXTW * ((progress(s.p[racerIdx]) - pr0) - (progress(s.p[2 + oppRacerIdx]) - po0));
    }
    return base;
}

// ---- opponent racer prediction: small pure-race search (calibrated on real games)
static double orEval(const double *rot, const int *thr, int ridx) {
    State s = cur;
    for (int k = 0; k < 4; k++) s.p[k].hit = false;
    for (int d = 0; d < DEPTH; d++) {
        for (int k = 0; k < 2; k++) {
            double r; int t;
            if (myPlanned) { r = myRot[k][d]; t = myThr[k][d]; } else heurMove(s.p[k], r, t);
            applyMove(s.p[k], r, t, s.boost[0]);
        }
        applyMove(s.p[ridx], rot[d], thr[d], s.boost[1]);
        double hr; int ht; hunterMove(s, 5 - ridx, s.p[racerIdx], hr, ht);
        applyMove(s.p[5 - ridx], hr, ht, s.boost[1]);
        movePods(s);
    }
    const Pod &p = s.p[ridx];
    double want = atan2(cpy[p.ncp] - p.y, cpx[p.ncp] - p.x) * 180 / PI;
    return progress(p) - fabs(normAng(want - p.ang)) * OR_ANG;
}
static void planOppRacer() {
    int ridx = 2 + oppRacerIdx;
    double rot[DEPTH], brot[DEPTH]; int thr[DEPTH], bthr[DEPTH];
    State w = cur;
    for (int d = 0; d < DEPTH; d++) {
        double r; int t; heurMove(w.p[ridx], r, t); brot[d] = r; bthr[d] = t;
        for (int k = 0; k < 4; k++) { double rr; int tt; if (k == ridx) { rr = r; tt = t; } else heurMove(w.p[k], rr, tt); applyMove(w.p[k], rr, tt, w.boost[k / 2]); }
        movePods(w);
    }
    double best = orEval(brot, bthr, ridx);
    for (int it = 0; it < OR_IT; it++) {
        memcpy(rot, brot, sizeof rot); memcpy(thr, bthr, sizeof thr);
        int d = rng() % DEPTH;
        if (rng() & 1) rot[d] = max(-18.0, min(18.0, rot[d] + (rnd01() * 2 - 1) * 18));
        else thr[d] = rnd01() < 0.3 ? MAXT : (int)(rnd01() * (MAXT + 1));
        double v = orEval(rot, thr, ridx);
        if (v > best) { best = v; memcpy(brot, rot, sizeof rot); memcpy(bthr, thr, sizeof thr); }
    }
    memcpy(orRot, brot, sizeof orRot); memcpy(orThr, bthr, sizeof orThr);
    orPlanned = true;
}

static inline void randomGene(Sol &s, int k, int d, double amp, bool allowSpecial) {
    double r = rnd01();
    if (r < 0.15) s.rot[k][d] = -18; else if (r < 0.3) s.rot[k][d] = 18;
    else if (r < 0.45) s.rot[k][d] = 0;
    else s.rot[k][d] = (rnd01() * 2 - 1) * 18;
    double q = rnd01();
    if (allowSpecial && q < 0.03) s.thr[k][d] = SHIELD;
    else if (allowSpecial && q < 0.05) s.thr[k][d] = BOOSTV;
    else if (q < 0.4) s.thr[k][d] = MAXT;
    else if (q < 0.5) s.thr[k][d] = 0;
    else s.thr[k][d] = (int)(rnd01() * (MAXT + 1));
    (void)amp;
}

static void mutate(Sol &s, double amp) {
    int k = rng() & 1, d = rng() % DEPTH;
    int what = rng() % 3;
    if (what == 0) {
        s.rot[k][d] = max(-18.0, min(18.0, s.rot[k][d] + (rnd01() * 2 - 1) * 36 * amp));
    } else if (what == 1) {
        if (s.thr[k][d] < 0 || rnd01() < 0.08) randomGene(s, k, d, amp, d == 0 || rnd01() < 0.3);
        else s.thr[k][d] = max(0, min(MAXT, (int)(s.thr[k][d] + (rnd01() * 2 - 1) * MAXT * amp)));
    } else {
        randomGene(s, k, d, amp, true);
    }
}

// shift a solution by one turn
static void shiftSol(Sol &s) {
    for (int k = 0; k < 2; k++) {
        for (int d = 0; d + 1 < DEPTH; d++) { s.rot[k][d] = s.rot[k][d + 1]; s.thr[k][d] = s.thr[k][d + 1]; }
        randomGene(s, k, DEPTH - 1, 1, false);
        s.thr[k][DEPTH - 1] = MAXT;
    }
}

// interception point: where on the enemy racer's predicted path our blocker can arrive first
static void computeIntercept() {
    icOn = false;
    if (!ICPT) return;
    Pod r = cur.p[2 + oppRacerIdx];
    const Pod &h = cur.p[1 - racerIdx];
    int bst = 0;
    for (int t = 1; t <= 40; t++) {
        double rot; int thr; heurMove(r, rot, thr);
        applyMove(r, rot, thr, bst);
        r.x += r.vx; r.y += r.vy;
        if ((r.x - cpx[r.ncp]) * (r.x - cpx[r.ncp]) + (r.y - cpy[r.ncp]) * (r.y - cpy[r.ncp]) < 600.0 * 600.0) r.ncp = (r.ncp + 1) % ncpN;
        r.x = round(r.x); r.y = round(r.y); r.vx = trunc(r.vx * 0.85); r.vy = trunc(r.vy * 0.85);
        double d = dist(h.x, h.y, r.x, r.y);
        if (d / IC_SPD + IC_MARG <= t) { icx = r.x; icy = r.y; icOn = true; return; }
    }
}

static Sol heuristicSol(bool mine) {
    // build a heuristic solution by simulating heuristic racer for both pods
    Sol so;
    State s = cur;
    for (int d = 0; d < DEPTH; d++) {
        for (int k = 0; k < 2; k++) {
            int idx = mine ? k : 2 + k;
            double r; int t;
            if (HSEED && mine && k != racerIdx) hunterMove(s, idx, s.p[2 + oppRacerIdx], r, t);
            else heurMove(s.p[idx], r, t);
            so.rot[k][d] = r; so.thr[k][d] = t;
        }
        for (int k = 0; k < 4; k++) {
            double r; int t;
            if (mine && k < 2) { r = so.rot[k][d]; t = so.thr[k][d]; }
            else heurMove(s.p[k], r, t);
            applyMove(s.p[k], r, t, s.boost[k / 2]);
        }
        movePods(s);
    }
    return so;
}

Sol search(bool mine, Sol *prev, double timeLimitMs, steady_clock::time_point start, int &iters) {
    const int POP = GA_POP;
    vector<Sol> pop(POP);
    int n = 0;
    if (prev) { pop[n] = *prev; n++; }
    pop[n++] = heuristicSol(mine);
    if (BSEED && mine && cur.boost[0] > 0) {
        // explicit boost candidates: the boost is otherwise rarely found by mutation
        Sol b = prev ? *prev : pop[n - 1]; b.thr[racerIdx][0] = BOOSTV; pop[n++] = b;
        Sol h = pop[prev ? 1 : 0]; h.thr[racerIdx][0] = BOOSTV; pop[n++] = h;
    }
    if (SSEED && mine && prev) {
        // explicit shield candidates when an enemy pod is close
        for (int k = 0; k < 2 && n < POP; k++) {
            bool close = false;
            for (int j = 2; j < 4; j++) if (dist(cur.p[k].x, cur.p[k].y, cur.p[j].x, cur.p[j].y) < 2000) close = true;
            if (close && cur.p[k].shieldCd == 0) { Sol c = *prev; c.thr[k][0] = SHIELD; pop[n++] = c; }
        }
    }
    if (MSEED && mine) {
        double save = HR_LEAD;
        HR_LEAD = 1.5; pop[n++] = heuristicSol(mine);
        HR_LEAD = 5; pop[n++] = heuristicSol(mine);
        HR_LEAD = save;
    }
    while (n < POP) {
        Sol s = pop[rng() % max(1, n)];
        for (int m = 0; m < 3; m++) mutate(s, 1.0);
        pop[n++] = s;
    }
    for (auto &s : pop) s.score = simulate(s, mine);
    iters = 0;
    while (true) {
        if ((iters & 15) == 0) {
            double el = duration<double, milli>(steady_clock::now() - start).count();
            if (el > timeLimitMs) break;
        }
        iters++;
        double progressFrac = min(1.0, duration<double, milli>(steady_clock::now() - start).count() / timeLimitMs);
        double amp = 1.0 - 0.9 * progressFrac;
        int pi = rng() % POP;
        Sol c = pop[pi];
        if (rnd01() < 0.2) {
            const Sol &o = pop[rng() % POP];
            for (int k = 0; k < 2; k++) if (rng() & 1) for (int d = 0; d < DEPTH; d++) { c.rot[k][d] = o.rot[k][d]; c.thr[k][d] = o.thr[k][d]; }
        }
        int nm = 1 + (rng() % 2);
        for (int m = 0; m < nm; m++) mutate(c, amp);
        c.score = simulate(c, mine);
        int worst = 0;
        for (int i = 1; i < POP; i++) if (pop[i].score < pop[worst].score) worst = i;
        if (c.score > pop[worst].score) pop[worst] = c;
    }
    int b = 0;
    for (int i = 1; i < POP; i++) if (pop[i].score > pop[b].score) b = i;
    return pop[b];
}

int main() {
    double timeScale = getenv("CG_TS") ? atof(getenv("CG_TS")) : 1.0;
    if (getenv("CG_P")) { stringstream ss(getenv("CG_P")); string tok; int i = 0; while (getline(ss, tok, ',') && i < 8) { if (!tok.empty()) P[i] = atof(tok.c_str()); i++; } }
    if (getenv("CG_URGW")) URGW = atof(getenv("CG_URGW"));
    if (getenv("CG_NOCONT")) CONT = false;
    if (getenv("CG_URGMIN")) URGSUM = false;
    if (getenv("CG_FINB")) FINB = atof(getenv("CG_FINB"));
    if (getenv("CG_URG")) URG = atof(getenv("CG_URG"));
    if (getenv("CG_HYST")) HYST = atof(getenv("CG_HYST"));
    if (getenv("CG_HMSW")) HM_SW = atof(getenv("CG_HMSW"));
    if (getenv("CG_HMPARK")) HM_PARK = atof(getenv("CG_HMPARK"));
    if (getenv("CG_HMLEAD")) HM_LEAD = atof(getenv("CG_HMLEAD"));
    if (getenv("CG_HOFF")) HOFF = atof(getenv("CG_HOFF"));
    if (getenv("CG_NOORACE")) ORACE = false;
    if (getenv("CG_ORIT")) OR_IT = atoi(getenv("CG_ORIT"));
    if (getenv("CG_NODRIFT")) DRIFT3 = false;
    if (getenv("CG_ASK")) ASK = atoi(getenv("CG_ASK"));
    if (getenv("CG_ASW")) ASW = atof(getenv("CG_ASW"));
    if (getenv("CG_NOURGSEL")) URGSEL = false;
    if (getenv("CG_OSR2")) OSR2 = true;
    if (getenv("CG_NOSSEED")) SSEED = false;
    if (getenv("CG_NOBSEED")) BSEED = false;
    if (getenv("CG_EXTW")) EXTW = atof(getenv("CG_EXTW"));
    if (getenv("CG_EXT")) EXT = atoi(getenv("CG_EXT"));
    if (getenv("CG_NSTY")) NSTY = atoi(getenv("CG_NSTY"));
    if (getenv("CG_OSFS")) OSFS = atof(getenv("CG_OSFS"));
    if (getenv("CG_NOOS")) OSRCH = false;
    if (getenv("CG_OSW")) OSW = atof(getenv("CG_OSW"));
    if (getenv("CG_OSF")) OSF = atof(getenv("CG_OSF"));
    if (getenv("CG_NOADAPT")) ADAPT = false;
    if (getenv("CG_ATEMP")) ATEMP = atof(getenv("CG_ATEMP"));
    if (getenv("CG_ACLR")) ACLR = atof(getenv("CG_ACLR"));
    if (getenv("CG_AFLOOR")) AFLOOR = atof(getenv("CG_AFLOOR"));
    if (getenv("CG_STKM")) STKM = atoi(getenv("CG_STKM"));
    if (getenv("CG_STK")) STK = atoi(getenv("CG_STK"));
    if (getenv("CG_STKR")) STKR = atof(getenv("CG_STKR"));
    if (getenv("CG_ROBUST")) ROBUST = atof(getenv("CG_ROBUST"));
    if (getenv("CG_MSEED")) MSEED = true;
    if (getenv("CG_NOHSEED")) HSEED = false;
    if (getenv("CG_INTER")) INTER = atof(getenv("CG_INTER"));
    if (getenv("CG_NOFINFIX")) FINFIX = false;
    if (getenv("CG_ICPT")) ICPT = atoi(getenv("CG_ICPT"));
    if (getenv("CG_ICSPD")) IC_SPD = atof(getenv("CG_ICSPD"));
    if (getenv("CG_ICMARG")) IC_MARG = atof(getenv("CG_ICMARG"));
    if (getenv("CG_HM2")) HM2 = atoi(getenv("CG_HM2"));
    if (getenv("CG_HRPRE")) HR_PRE = atof(getenv("CG_HRPRE"));
    if (getenv("CG_HRPR")) HR_PR = atof(getenv("CG_HRPR"));
    if (getenv("CG_HM2ME")) HM2ME = atoi(getenv("CG_HM2ME"));
    if (getenv("CG_POP")) GA_POP = atoi(getenv("CG_POP"));
    if (getenv("CG_HRLEAD")) HR_LEAD = atof(getenv("CG_HRLEAD"));
    if (getenv("CG_HRANG")) HR_ANG = atof(getenv("CG_HRANG"));
    if (getenv("CG_HMT")) HMT = atof(getenv("CG_HMT"));
    if (getenv("CG_NOSHM")) SHIELDMODEL = false;
    if (getenv("CG_MAXT")) MAXT = atoi(getenv("CG_MAXT"));
    cin >> laps >> ncpN;
    for (int i = 0; i < ncpN; i++) cin >> cpx[i] >> cpy[i];
    totalCps = laps * ncpN;
    int passed[4] = {0, 0, 0, 0}, lastCp[4] = {-1, -1, -1, -1};
    int myBoost = 1, oppBoost = 1;
    int shieldCd[4] = {0, 0, 0, 0};
    int timeoutT[4] = {100, 100, 100, 100};
    int sincePass[4] = {0, 0, 0, 0};
    double ROB0 = ROBUST;
    Sol best, oppBest;
    bool haveBest = false, haveOpp = false;
    while (true) {
        auto start = steady_clock::now();
        State prevCur = cur; int prevR0 = racerIdx, prevO0 = oppRacerIdx;
        for (int i = 0; i < 4; i++) {
            int x, y, vx, vy, ang, nc;
            if (!(cin >> x >> y >> vx >> vy >> ang >> nc)) return 0;
            if (i == 0) start = steady_clock::now();  // turn timer starts when input arrives
            if (turnNo > 0 && i >= 2) {
                double pvx = cur.p[i].vx, pvy = cur.p[i].vy;
                if (hypot(vx - pvx * 1.0, vy - pvy * 1.0) > 500 && hypot(vx, vy) > hypot(pvx, pvy) + 300) oppBoost = 0;
            }
            sincePass[i]++;
            if (lastCp[i] >= 0 && nc != lastCp[i]) { passed[i]++; timeoutT[i] = timeoutT[i ^ 1] = 100; sincePass[i] = 0; }
            lastCp[i] = nc;
            Pod &p = cur.p[i];
            p.x = x; p.y = y; p.vx = vx; p.vy = vy; p.ang = ang; p.ncp = nc; p.passed = passed[i];
            p.shieldCd = shieldCd[i]; p.shieldOn = false; p.timeout = timeoutT[i];
        }
        if (turnNo == 0) {
            for (int i = 0; i < 4; i++) {
                Pod &p = cur.p[i];
                p.ang = atan2(cpy[p.ncp] - p.y, cpx[p.ncp] - p.x) * 180 / PI;
                if (p.ang < 0) p.ang += 360;
            }
        }
        // opponent boost detection: crude (speed jump)
        cur.boost[0] = myBoost; cur.boost[1] = oppBoost;
        if (ADAPT && turnNo > 0) {
            // online model selection for the opponent blocker: which model predicted its last move best?
            int ob = 2 + (1 - prevO0);
            const Pod &pb = prevCur.p[ob];
            bool clear = true;
            for (int k = 0; k < 4; k++) if (k != ob && dist(prevCur.p[k].x, prevCur.p[k].y, pb.x, pb.y) < ACLR) clear = false;
            if (clear) {
                for (int m = 0; m < 3; m++) {
                    double r; int t;
                    if (m == 0) hunterMove(prevCur, ob, prevCur.p[prevR0], r, t);
                    else if (m == 1) heurMove(pb, r, t);
                    else { r = 0; t = 0; }
                    Pod q = pb; int bst = 0;
                    applyMove(q, r, t, bst);
                    q.x += q.vx; q.y += q.vy;
                    double e = dist(q.x, q.y, cur.p[ob].x, cur.p[ob].y);
                    errM[m] = (1 - AEMA) * errM[m] + AEMA * e;
                }
                double w[3], sw = 0, prior[3] = {0.7, 0.3, 0.1};
                double emin = min(errM[0], min(errM[1], errM[2]));
                for (int m = 0; m < 3; m++) { w[m] = prior[m] * exp(-(errM[m] - emin) / ATEMP); sw += w[m]; }
                for (int m = 0; m < 3; m++) w[m] /= sw;
                if (w[0] < AFLOOR) { double rest = w[1] + w[2]; w[1] *= (1 - AFLOOR) / rest; w[2] *= (1 - AFLOOR) / rest; w[0] = AFLOOR; }
                for (int m = 0; m < 3; m++) W3[m] = w[m];
            }
        }
        {
            // role hysteresis: keep the current racer unless the other pod is clearly ahead
            static int prevR = -1, prevO = -1;
            double H = P[5] >= 0 ? HYST : 0;
            if (prevR < 0) racerIdx = progress(cur.p[0]) >= progress(cur.p[1]) ? 0 : 1;
            else racerIdx = progress(cur.p[1 - prevR]) > progress(cur.p[prevR]) + H ? 1 - prevR : prevR;
            if (prevO < 0) oppRacerIdx = progress(cur.p[2]) >= progress(cur.p[3]) ? 0 : 1;
            else oppRacerIdx = progress(cur.p[2 + 1 - prevO]) > progress(cur.p[2 + prevO]) + H ? 1 - prevO : prevO;
            prevR = racerIdx; prevO = oppRacerIdx;
            static int racerSince = 0, lastRacer = -1, lastRacerPassed = -1;
            if (racerIdx != lastRacer || cur.p[racerIdx].passed != lastRacerPassed) racerSince = 0; else racerSince++;
            lastRacer = racerIdx; lastRacerPassed = cur.p[racerIdx].passed;
            ROBUST = (STK > 0 && racerSince > STK) ? STKR : ROB0;
            urgPod = -1;
            if (URGSEL) {
                const Pod &r = cur.p[racerIdx], &ob = cur.p[2 + 1 - oppRacerIdx];
                if (racerSince > 15 && dist(r.x, r.y, ob.x, ob.y) < 2500) urgPod = 1 - racerIdx;
            }
            BMODEL = (STK > 0 && racerSince > STK && STKM) ? -1 : 0;
            {
                const Pod &r = cur.p[racerIdx], &ob = cur.p[2 + 1 - oppRacerIdx];
                assistOn = ASK > 0 && racerSince > ASK && dist(r.x, r.y, ob.x, ob.y) < 3000;
            }
        }

        computeIntercept();
        double total = (turnNo == 0 ? 600 : 42) * timeScale;
        int it1 = 0, it2 = 0;
        bool useOpp = OSRCH || USEOPP || getenv("CG_OPP") != nullptr || P[7] > 0;
        oppPlanned = false;
        if (useOpp) {
            if (haveBest) {
                Sol tmp = best; shiftSol(tmp);
                for (int k = 0; k < 2; k++) for (int d = 0; d < DEPTH; d++) { myRot[k][d] = tmp.rot[k][d]; myThr[k][d] = tmp.thr[k][d]; }
                myPlanned = getenv("CG_NOMYPLAN") == nullptr;
            }
            if (haveOpp) shiftSol(oppBest);
            oppStyle = 0;
            double lim = total * (P[7] > 0 ? P[7] : (NSTY > 1 ? OSFS : OSF));
            oppBest = search(false, haveOpp ? &oppBest : nullptr, lim, start, it1);
            for (int k = 0; k < 2; k++) for (int d = 0; d < DEPTH; d++) { oppRot[k][d] = oppBest.rot[k][d]; oppThr[k][d] = oppBest.thr[k][d]; }
            static Sol oppBestS[MAXSTY];
            for (int st = 1; st < NSTY; st++) {
                oppStyle = st;
                if (haveOpp) shiftSol(oppBestS[st]);
                int itx = 0;
                oppBestS[st] = search(false, haveOpp ? &oppBestS[st] : nullptr, lim * (st + 1), start, itx);
                for (int k = 0; k < 2; k++) for (int d = 0; d < DEPTH; d++) { oppRotS[st][k][d] = oppBestS[st].rot[k][d]; oppThrS[st][k][d] = oppBestS[st].thr[k][d]; }
            }
            oppStyle = 0;
            haveOpp = true;
            oppPlanned = true;
        }
        orPlanned = false;
        if (ORACE) {
            if (haveBest && !myPlanned) {
                Sol tmp = best; shiftSol(tmp);
                for (int k = 0; k < 2; k++) for (int d = 0; d < DEPTH; d++) { myRot[k][d] = tmp.rot[k][d]; myThr[k][d] = tmp.thr[k][d]; }
                myPlanned = true;
            }
            planOppRacer();
            myPlanned = false;  // only used inside the opponent-racer planning
        }
        // 2) my search
        if (haveBest) shiftSol(best);
        if (OSR2 && oppPlanned) {
            int itx = 0;
            best = search(true, haveBest ? &best : nullptr, total * 0.6, start, it2);
            haveBest = true;
            for (int k = 0; k < 2; k++) for (int d = 0; d < DEPTH; d++) { myRot[k][d] = best.rot[k][d]; myThr[k][d] = best.thr[k][d]; }
            myPlanned = true; oppPlanned = false;
            oppBest = search(false, &oppBest, total * 0.75, start, itx);
            for (int k = 0; k < 2; k++) for (int d = 0; d < DEPTH; d++) { oppRot[k][d] = oppBest.rot[k][d]; oppThr[k][d] = oppBest.thr[k][d]; }
            oppPlanned = true; myPlanned = false;
            best = search(true, &best, total, start, itx);
            it2 += itx;
        } else
        best = search(true, haveBest ? &best : nullptr, total, start, it2);
        haveBest = true;

        {
            cerr << "P";
            for (int k = 0; k < 4; k++) cerr << " " << (int)cur.p[k].x << "," << (int)cur.p[k].y << ",c" << cur.p[k].passed;
            cerr << " R" << racerIdx << oppRacerIdx << endl;
            if (getenv("CG_FULL") || FULLDBG) {
                cerr << "S";
                for (int k = 0; k < 4; k++) cerr << " " << (int)cur.p[k].x << " " << (int)cur.p[k].y << " " << (int)cur.p[k].vx << " " << (int)cur.p[k].vy << " " << (int)cur.p[k].ang << " " << cur.p[k].ncp;
                cerr << endl;
            }
        }
        for (int k = 0; k < 2; k++) {
            Pod &p = cur.p[k];
            double a = (p.ang + best.rot[k][0]) * PI / 180;
            int tx = (int)round(p.x + cos(a) * 10000), ty = (int)round(p.y + sin(a) * 10000);
            int t = best.thr[k][0];
            if (shieldCd[k] > 0) shieldCd[k]--;
            if (t == SHIELD) { cout << tx << " " << ty << " SHIELD\n"; shieldCd[k] = 3; }
            else if (t == BOOSTV && myBoost > 0) { cout << tx << " " << ty << " BOOST\n"; myBoost = 0; }
            else cout << tx << " " << ty << " " << (t < 0 ? MAXT : t) << "\n";
        }
        cout.flush();
        for (int i = 0; i < 4; i++) timeoutT[i]--;
        {
            State s2 = cur;
            for (int k = 0; k < 2; k++) applyMove(s2.p[k], best.rot[k][0], best.thr[k][0], s2.boost[0]);
            for (int k = 0; k < 2; k++) applyMove(s2.p[2 + k], oppRot[k][0], oppThr[k][0], s2.boost[1]);
            movePods(s2);

        }
        if (getenv("CG_DBG")) {
            State s2 = cur;
            for (int d = 0; d < DEPTH; d++) {
                for (int k = 0; k < 2; k++) applyMove(s2.p[k], best.rot[k][d], best.thr[k][d], s2.boost[0]);
                for (int k = 0; k < 2; k++) applyMove(s2.p[2 + k], oppRot[k][d], oppThr[k][d], s2.boost[1]);
                movePods(s2);
                cerr << "  d" << d;
                for (int k = 0; k < 4; k++) cerr << " [" << s2.p[k].x << "," << s2.p[k].y << " p" << s2.p[k].passed << " " << (int)progress(s2.p[k]) << "]";
                cerr << " th=" << best.thr[0][d] << "/" << best.thr[1][d] << endl;
            }
            cerr << "  eval=" << evaluate(s2, true) << endl;
        }
        cerr << "W " << (int)(W3[0]*100) << " " << (int)(W3[1]*100) << " " << (int)(W3[2]*100) << " e " << (int)errM[0] << " " << (int)errM[1] << " " << (int)errM[2] << endl;
        cerr << "t=" << turnNo << " it=" << it1 << "/" << it2 << " sc=" << (long long)best.score << endl;
        turnNo++;
    }
}
