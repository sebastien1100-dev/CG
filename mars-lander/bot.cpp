// Mars Lander (fuel optimisation): rolling genetic search over the whole remaining flight.
// A plan is a list of (target angle, target power) per turn; the simulator replays the exact physics
// until touchdown. Fitness: fuel left when the landing is valid, else a penalty that leads toward the pad.
#include <bits/stdc++.h>
using namespace std;
using namespace std::chrono;

static const double G = 3.711;
int N; double SX[32], SY[32];
double LX1, LX2, LY, MAXG;
double MARG = 20, VY_LIM = 40.3, VX_LIM = 20.3, FA_K = 3, FA_C = 60;
double TURN_MS = 90, FIRST_MS = 900;

struct St { double x, y, vx, vy; int fuel, rot, pw; };
static const int L = 160;           // genes (turns) in a plan
struct Plan { int8_t a[L]; int8_t p[L]; double score; int len = L; };
int g_lastT = L;

static inline uint32_t rng() { static uint32_t s = 2463534242u; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static inline double rnd01() { return (rng() & 0xFFFFFF) / double(0x1000000); }
double SINT[181], COST[181];

// returns 0 flying, 1 hit ground (sets hx), 2 out of the map
static inline int stepSt(St &s, int ta, int tp, double &hx) {
    int da = ta - s.rot; if (da > 15) da = 15; if (da < -15) da = -15; s.rot += da;
    int dp = tp - s.pw; if (dp > 1) dp = 1; if (dp < -1) dp = -1; s.pw += dp;
    if (s.pw > s.fuel) s.pw = s.fuel;
    s.fuel -= s.pw;
    double ax = -s.pw * SINT[s.rot + 90], ay = s.pw * COST[s.rot + 90] - G;
    double nx = s.x + s.vx + ax * 0.5, ny = s.y + s.vy + ay * 0.5;
    s.vx += ax; s.vy += ay;
    if (nx < 0 || nx >= 7000 || ny >= 3000) { s.x = nx; s.y = ny; return 2; }
    if (s.y > MAXG && ny > MAXG) { s.x = nx; s.y = ny; return 0; }
    // segment (x,y)-(nx,ny) against ground segments
    double lo = min(s.x, nx), hi = max(s.x, nx);
    for (int i = 0; i + 1 < N; i++) {
        if (SX[i + 1] < lo || SX[i] > hi) continue;
        // intersection of two segments
        double x1 = s.x, y1 = s.y, x2 = nx, y2 = ny, x3 = SX[i], y3 = SY[i], x4 = SX[i + 1], y4 = SY[i + 1];
        double den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
        if (fabs(den) < 1e-12) continue;
        double t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den;
        double u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den;
        if (t >= 0 && t <= 1 && u >= 0 && u <= 1) { hx = x1 + t * (x2 - x1); s.x = nx; s.y = ny; return 1; }
    }
    if (ny < 0) { hx = nx; s.x = nx; s.y = ny; return 1; }
    s.x = nx; s.y = ny; return 0;
}

// landing rule shared by search and output: close above the pad, aim vertical
static inline int forceAngle(const St &s, int ta) {
    if (s.x > LX1 && s.x < LX2) {
        double h = s.y - LY;
        if (h < -s.vy * FA_K + FA_C || h < FA_C) return 0;
    }
    return ta;
}

static double evalPlan(St s, const Plan &pl) {
    double hx = 0;
    for (int t = 0; t < 400; t++) {
        int g = t < L ? t : L - 1;
        int ta = forceAngle(s, pl.a[g]);
        int r = stepSt(s, ta, pl.p[g], hx);
        if (r) g_lastT = min(L, t + 1);
        if (r == 2) return -1e6 + s.fuel;
        if (r == 1) {
            double dxp = 0;
            if (hx < LX1 + MARG) dxp = LX1 + MARG - hx; else if (hx > LX2 - MARG) dxp = hx - (LX2 - MARG);
            double ex = max(0.0, fabs(s.vx) - VX_LIM), ey = max(0.0, -s.vy - VY_LIM);
            if (dxp > 0) return -200000 - dxp * 20 - (fabs(s.vx) + fabs(s.vy)) * 5;
            if (ex > 0 || ey > 0 || s.rot != 0) return -100000 - ex * 300 - ey * 300 - abs(s.rot) * 100;
            return s.fuel;
        }
    }
    g_lastT = L; return -1e6;
}
static inline void scorePlan(const St &s, Plan &p) { p.score = evalPlan(s, p); p.len = g_lastT; }

static void randomPlan(Plan &p, const St &s) {
    int a = s.rot, w = s.pw;
    for (int i = 0; i < L; i++) {
        if (i % 8 == 0) { a = max(-90, min(90, a + (int)(rng() % 61) - 30)); w = rng() % 5; }
        p.a[i] = a; p.p[i] = w;
    }
}
int USE_LEN = 1;
static void mutate(Plan &p, int from) {
    int hi = USE_LEN ? max(from + 1, min(L, p.len + 1)) : L;
    int i = from + rng() % (hi - from);
    int len = 1 + rng() % 12;
    int k = rng() % 4;
    for (int j = i; j < min(L, i + len); j++) {
        if (k == 0) p.a[j] = max(-90, min(90, (int)p.a[j] + (int)(rng() % 31) - 15));
        else if (k == 1) p.p[j] = max(0, min(4, (int)p.p[j] + (int)(rng() % 3) - 1));
        else if (k == 2) p.a[j] = p.a[i];
        else p.p[j] = p.p[i];
    }
}


// the earlier hand-written controller (passes every test): used as a seed plan and as a fallback
static void policy(const St &s, int &oa, int &op) {
    const double M = 200; double x = s.x, y = s.y, hs = s.vx, vs = s.vy;
    int d; double dist;
    if (x < LX1 + M) { d = 1; dist = LX1 + M - x; } else if (x > LX2 - M) { d = -1; dist = x - (LX2 - M); } else { d = 0; dist = 0; }
    bool over = LX1 + 30 < x && x < LX2 - 30;
    double lo = min(x, LX1), hi = max(x, LX2), hmax = LY;
    if (!over) for (int i = 0; i < N; i++) if (SX[i] >= lo && SX[i] <= hi) hmax = max(hmax, SY[i]);
    double alt = y - hmax;
    double tgt = d * min(55.0, sqrt(2 * 1.0 * dist)), err = hs - tgt;
    double a; int p;
    if (over && alt < 80 + 4 * fabs(vs) && fabs(hs) <= 18) {
        a = 0; p = vs < -33 ? 4 : 3;
        if (alt > 30 + 2 * fabs(vs) && fabs(hs) > 5) a = round(max(-10.0, min(10.0, hs * 1.5)));
    } else {
        double lim;
        if (alt < 250 + 5 * max(0.0, -vs) || vs < -45) lim = 12;
        else if (alt > 1000 && vs > -40) lim = 60;
        else if (alt > 500 && vs > -30) lim = 40;
        else lim = 22;
        a = round(max(-lim, min(lim, err * 2.0)));
        if (fabs(err) < 3 && !(d == 0 && over)) a = 0;
        p = 4;
        if (d == 0 && fabs(err) < 5) { p = vs < -33 ? 4 : (vs < -20 ? 3 : 2); a = round(max(-lim, min(lim, err * 2.0))); }
        else if (fabs(a) < 15 && vs > 0 && alt > 300) p = 3;
        if (y + 6 * vs > 2850 && alt > 300) p = 2;
    }
    oa = (int)a; op = p;
}
static void policyPlan(Plan &pl, St s) {
    double hx = 0;
    for (int t = 0; t < L; t++) {
        int a, p; policy(s, a, p); pl.a[t] = a; pl.p[t] = p;
        if (stepSt(s, a, p, hx)) { for (int k = t + 1; k < L; k++) { pl.a[k] = 0; pl.p[k] = 4; } break; }
    }
}

static const int POP = 60;
vector<Plan> pop;
static Plan search(const St &s, double ms, bool fresh) {
    auto t0 = steady_clock::now();
    if (fresh || pop.empty()) {
        pop.assign(POP, Plan());
        for (auto &p : pop) randomPlan(p, s);
    } else {
        for (auto &p : pop) { memmove(p.a, p.a + 1, L - 1); memmove(p.p, p.p + 1, L - 1); }
    }
    { int w = rng() % POP; policyPlan(pop[w], s); }
    for (auto &p : pop) scorePlan(s, p);
    long it = 0;
    while (true) {
        if ((it & 31) == 0 && duration<double, milli>(steady_clock::now() - t0).count() > ms) break;
        it++;
        // tournament
        auto pick = [&]() -> Plan & { Plan &a = pop[rng() % POP], &b = pop[rng() % POP]; return a.score > b.score ? a : b; };
        Plan c = pick();
        if (rng() & 1) {
            Plan &d = pick(); int cut = rng() % L;
            if (rng() & 1) { memcpy(c.a + cut, d.a + cut, L - cut); memcpy(c.p + cut, d.p + cut, L - cut); }
            else { for (int j = 0; j < L; j++) if (rng() & 1) { c.a[j] = d.a[j]; c.p[j] = d.p[j]; } }
        }
        int nm = 1 + rng() % 3; for (int k = 0; k < nm; k++) mutate(c, 0);
        if (rnd01() < 0.03) randomPlan(c, s);
        scorePlan(s, c);
        int w = 0; for (int i = 1; i < POP; i++) if (pop[i].score < pop[w].score) w = i;
        if (c.score >= pop[w].score) pop[w] = c;
    }
    int b = 0; for (int i = 1; i < POP; i++) if (pop[i].score > pop[b].score) b = i;
    fprintf(stderr, "it=%ld best=%.0f\n", it, pop[b].score);
    return pop[b];
}


// simulated annealing on one plan (window mutations), objective = evalPlan
static Plan saPolish(const St &s, Plan cur, double ms, double T0) {
    auto t0 = steady_clock::now();
    scorePlan(s, cur); Plan best = cur; long it = 0;
    while (true) {
        double el = 0;
        if ((it & 63) == 0) { el = duration<double, milli>(steady_clock::now() - t0).count(); if (el > ms) break; }
        it++;
        el = duration<double, milli>(steady_clock::now() - t0).count();
        double temp = T0 * pow(0.01, el / ms);
        Plan c = cur; int nm = 1 + rng() % 2; for (int k = 0; k < nm; k++) mutate(c, 0);
        scorePlan(s, c);
        if (c.score >= cur.score || rnd01() < exp((c.score - cur.score) / temp)) { cur = c; if (cur.score > best.score) best = cur; }
    }
    return best;
}

static void setGround(const vector<pair<int,int>> &pts) {
    N = pts.size();
    for (int i = 0; i < N; i++) { SX[i] = pts[i].first; SY[i] = pts[i].second; }
    MAXG = 0; for (int i = 0; i < N; i++) MAXG = max(MAXG, SY[i]);
    for (int i = 0; i + 1 < N; i++) if (SY[i] == SY[i + 1] && SX[i + 1] - SX[i] >= 1000) { LX1 = SX[i]; LX2 = SX[i + 1]; LY = SY[i]; }
    for (int a = -90; a <= 90; a++) { SINT[a + 90] = sin(a * M_PI / 180); COST[a + 90] = cos(a * M_PI / 180); }
}


// one decision: MODE 0 = GA only; MODE 1 = GA share then SA on the kept plan
int MODE = 1; double GA_FRAC = 0.5, SA_T0 = 3;
Plan kept; bool haveKept = false;
static Plan decide(const St &s, double ms, bool first) {
    if (MODE == 0) return search(s, ms, first);
    auto t0 = steady_clock::now();
    if (haveKept && !first) { memmove(kept.a, kept.a + 1, L - 1); memmove(kept.p, kept.p + 1, L - 1); scorePlan(s, kept); }
    bool feas = haveKept && !first && kept.score > 0;
    if (!feas) {
        Plan g = search(s, ms * (first ? GA_FRAC : 0.6), first);
        if (!haveKept || first || g.score > kept.score) kept = g;
        haveKept = true;
    } else if (rnd01() < 0.3) {
        // keep the GA population alive so it can still offer alternatives
        Plan g = search(s, ms * 0.3, false);
        if (g.score > kept.score) kept = g;
    }
    double left = ms - duration<double, milli>(steady_clock::now() - t0).count();
    if (left > 1) kept = saPolish(s, kept, left, SA_T0);
    return kept;
}

#ifdef LOCAL
// LOCAL: plays the test maps with the same simulator (the referee is assumed identical)
int main(int argc, char **argv) {
    if (getenv("ML_MS")) TURN_MS = FIRST_MS = atof(getenv("ML_MS"));
    if (getenv("ML_FIRST")) FIRST_MS = atof(getenv("ML_FIRST"));
    if (getenv("ML_LEN")) USE_LEN = atoi(getenv("ML_LEN"));
    if (getenv("ML_MODE")) MODE = atoi(getenv("ML_MODE"));
    if (getenv("ML_GAF")) GA_FRAC = atof(getenv("ML_GAF"));
    if (getenv("ML_SAT0")) SA_T0 = atof(getenv("ML_SAT0"));
    if (getenv("ML_VY")) VY_LIM = atof(getenv("ML_VY"));
    if (getenv("ML_VX")) VX_LIM = atof(getenv("ML_VX"));
    if (getenv("ML_FAK")) FA_K = atof(getenv("ML_FAK"));
    if (getenv("ML_FAC")) FA_C = atof(getenv("ML_FAC"));
    vector<vector<pair<int,int>>> G5 = {
        {{0,100},{1000,500},{1500,1500},{3000,1000},{4000,150},{5500,150},{6999,800}},
        {{0,100},{1000,500},{1500,100},{3000,100},{3500,500},{3700,200},{5000,1500},{5800,300},{6000,1000},{6999,2000}},
        {{0,100},{1000,500},{1500,1500},{3000,1000},{4000,150},{5500,150},{6999,800}},
        {{0,1000},{300,1500},{350,1400},{500,2000},{800,1800},{1000,2500},{1200,2100},{1500,2400},{2000,1000},{2200,500},{2500,100},{2900,800},{3000,500},{3200,1000},{3500,2000},{3800,800},{4000,200},{5000,200},{5500,1500},{6999,2800}},
        {{0,1000},{300,1500},{350,1400},{500,2100},{1500,2100},{2000,200},{2500,500},{2900,300},{3000,200},{3200,1000},{3500,500},{3800,800},{4000,200},{4200,800},{4800,600},{5000,1200},{5500,900},{6000,500},{6500,300},{6999,500}}};
    St S5[5] = {{2500,2700,0,0,550,0,0},{6500,2800,-100,0,600,90,0},{6500,2800,-90,0,750,90,0},{500,2700,100,0,800,-90,0},{6500,2700,-50,0,1000,90,0}};
    int only = argc > 1 ? atoi(argv[1]) : 0; int tot = 0;
    if (getenv("ML_SEED")) for (int k = atoi(getenv("ML_SEED")) * 7919; k > 0; k--) rng();
    if (getenv("ML_PERT")) { mt19937 g(atoi(getenv("ML_PERT")));
        for (auto &s : S5) { s.x = min(6900.0, max(100.0, s.x + (int)(g() % 401) - 200)); s.y = min(2900.0, s.y + (int)(g() % 301) - 200); s.vx += (int)(g() % 21) - 10; s.vy += (int)(g() % 11) - 5; } }
    for (int k = 1; k <= 5; k++) {
        if (only && k != only) continue;
        setGround(G5[k - 1]); pop.clear(); haveKept = false;
        St s = S5[k - 1]; double hx; int res = 0, t = 0;
        for (; t < 500; t++) {
            Plan p = decide(s, t == 0 ? FIRST_MS : TURN_MS, t == 0);
            if (t == 0 && getenv("ML_SA")) { p = saPolish(s, p, atof(getenv("ML_SA")), getenv("ML_T0") ? atof(getenv("ML_T0")) : 5); for (auto &q : pop) q = p; fprintf(stderr, "SA -> %.0f\n", p.score); }
            int ta = forceAngle(s, p.a[0]);
            res = stepSt(s, ta, p.p[0], hx);
            if (getenv("ML_V")) fprintf(stderr, "t=%d a=%d p=%d x=%.0f y=%.0f vx=%.1f vy=%.1f f=%d rot=%d sc=%.0f res=%d\n", t, ta, (int)p.p[0], s.x, s.y, s.vx, s.vy, s.fuel, s.rot, p.score, res);
            if (res) break;
        }
        bool ok = res == 1 && hx >= LX1 && hx <= LX2 && s.rot == 0 && fabs(s.vx) < 20.5 && s.vy > -40.5;
        printf("map %d %s fuel %d (t=%d vx=%.1f vy=%.1f rot=%d)\n", k, ok ? "OK" : "FAIL", s.fuel, t, s.vx, s.vy, s.rot);
        if (ok) tot += s.fuel;
    }
    printf("TOTAL %d\n", tot);
}
#else
int main() {
    int n; cin >> n; vector<pair<int,int>> pts(n);
    for (auto &p : pts) cin >> p.first >> p.second;
    setGround(pts);
    St s; bool have = false; int turn = 0;
    while (true) {
        int x, y, hs, vs, f, r, p;
        if (!(cin >> x >> y >> hs >> vs >> f >> r >> p)) break;
        auto t0 = steady_clock::now();
        if (!have || fabs(s.x - x) > 1.01 || fabs(s.y - y) > 1.01 || fabs(s.vx - hs) > 1.01 || fabs(s.vy - vs) > 1.01 || s.fuel != f) {
            if (have) fprintf(stderr, "MM\n");
            s = {(double)x, (double)y, (double)hs, (double)vs, f, r, p}; have = true;
        }
        double used = duration<double, milli>(steady_clock::now() - t0).count();
        Plan pl = decide(s, (turn == 0 ? FIRST_MS : TURN_MS) - used, turn == 0);
        int ta = forceAngle(s, pl.a[0]);
        double hx; St nx = s; stepSt(nx, ta, pl.p[0], hx);
        printf("%d %d\n", ta, (int)pl.p[0]); fflush(stdout);
        s = nx; turn++;
    }
}
#endif
