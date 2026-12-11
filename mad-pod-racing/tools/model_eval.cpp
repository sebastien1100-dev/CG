// Offline evaluation of opponent models against real games.
// Build: g++ -O2 -std=c++17 -I.. -o model_eval model_eval.cpp
// Usage: ./model_eval dataset.txt [model...]
// For each turn, my pods replay their real commands; opponent pods follow the model.
// Prints the mean position error of the opponent racer / blocker after H turns.
#define main bot_main
#include "../bot.cpp"
#undef main

struct Turn {
    int t;
    Pod p[4];
    int tx[4], ty[4];
    int thr[4];  // >=0 thrust, SHIELD, BOOSTV
};
struct Game {
    vector<Turn> turns;
    int laps, n;
    double cx[8], cy[8];
};

static void cmdToMove(const Pod &p, int tx, int ty, int thr, double &rot, int &t) {
    double want = atan2(ty - p.y, tx - p.x) * 180 / PI;
    double da = normAng(want - p.ang);
    rot = max(-18.0, min(18.0, da));
    t = thr;
}

// model ids: 0 = repeat-heuristic racer for both; 1 = racer + hunter model (current bot);
// 2 = constant last command (target point and thrust kept from the previous turn)
static int MODEL = 1;

// --- model 3: opponent racer from a small pure-race search (my pods replay real moves)
static int GA_IT = 300;
static double RACE_ANG = 0.3;
struct RSol { double rot[DEPTH]; int thr[DEPTH]; double sc; };
static const Game *CG_GAME; static size_t CG_I;
static double raceEval(const State &s0, const RSol &r, int ridx, int H) {
    State s = s0;
    for (int d = 0; d < DEPTH; d++) {
        if (CG_I + d < CG_GAME->turns.size()) {
            const Turn &Td = CG_GAME->turns[CG_I + d];
            for (int k = 0; k < 2; k++) {
                double rr; int t;
                double want = atan2(Td.ty[k] - s.p[k].y, Td.tx[k] - s.p[k].x) * 180 / PI;
                rr = max(-18.0, min(18.0, normAng(want - s.p[k].ang))); t = Td.thr[k];
                applyMove(s.p[k], rr, t, s.boost[0]);
            }
        }
        applyMove(s.p[ridx], r.rot[d], r.thr[d], s.boost[1]);
        double hr; int ht; hunterMove(s, 5 - ridx, s.p[racerIdx], hr, ht);
        applyMove(s.p[5 - ridx], hr, ht, s.boost[1]);
        movePods(s);
    }
    const Pod &p = s.p[ridx];
    double want = atan2(cpy[p.ncp] - p.y, cpx[p.ncp] - p.x) * 180 / PI;
    return progress(p) - fabs(normAng(want - p.ang)) * RACE_ANG;
}
static RSol gaRacer(const State &s, int ridx) {
    RSol best; State w = s;
    for (int d = 0; d < DEPTH; d++) {  // heuristic seed
        double r; int t; heurMove(w.p[ridx], r, t); best.rot[d] = r; best.thr[d] = t;
        applyMove(w.p[ridx], r, t, w.boost[1]); movePods(w);
    }
    best.sc = raceEval(s, best, ridx, DEPTH);
    for (int it = 0; it < GA_IT; it++) {
        RSol c = best;
        int d = rng() % DEPTH;
        if (rng() & 1) c.rot[d] = max(-18.0, min(18.0, c.rot[d] + (rnd01() * 2 - 1) * 18));
        else c.thr[d] = rnd01() < 0.3 ? MAXT : (int)(rnd01() * (MAXT + 1));
        c.sc = raceEval(s, c, ridx, DEPTH);
        if (c.sc > best.sc) best = c;
    }
    return best;
}
static RSol curRacerPlan; static int curPlanDepth;

static void oppMove(const State &s, int idx, int k, int lastTx, int lastTy, int lastThr, double &r, int &t) {
    const Pod &p = s.p[idx];
    if (MODEL == 2) {
        cmdToMove(p, lastTx, lastTy, lastThr == BOOSTV ? MAXT : lastThr, r, t);
        return;
    }
    if (MODEL >= 1 && k != oppRacerIdx) { hunterMove(s, idx, s.p[racerIdx], r, t); return; }
    if (MODEL == 3 || (MODEL == 4 && !p.hit)) { r = curRacerPlan.rot[curPlanDepth]; t = curRacerPlan.thr[curPlanDepth]; return; }
    heurMove(p, r, t);
}

int main(int argc, char **argv) {
    if (getenv("CG_HRLEAD")) HR_LEAD = atof(getenv("CG_HRLEAD"));
    if (getenv("CG_HRPRE")) HR_PRE = atof(getenv("CG_HRPRE"));
    if (getenv("CG_HRCOS")) HR_COS = true;
    if (getenv("CG_HRANG")) HR_ANG = atof(getenv("CG_HRANG"));
    if (getenv("CG_HMLEAD")) HM_LEAD = atof(getenv("CG_HMLEAD"));
    if (getenv("CG_HMSW")) HM_SW = atof(getenv("CG_HMSW"));
    if (getenv("CG_HMT")) HMT = atof(getenv("CG_HMT"));
    if (getenv("CG_NOSHM")) SHIELDMODEL = false;
    if (getenv("GA_IT")) GA_IT = atoi(getenv("GA_IT"));
    if (getenv("RACE_ANG")) RACE_ANG = atof(getenv("RACE_ANG"));
    ifstream in(argv[1]);
    vector<Game> games;
    string tok;
    while (in >> tok) {
        if (tok == "G") {
            Game g;
            in >> g.laps >> g.n;
            for (int i = 0; i < g.n; i++) in >> g.cx[i] >> g.cy[i];
            games.push_back(g);
        } else if (tok == "T") {
            Turn tr;
            in >> tr.t;
            for (int k = 0; k < 4; k++) {
                int x, y, vx, vy, a, nc, pa, cd;
                in >> x >> y >> vx >> vy >> a >> nc >> pa >> cd;
                tr.p[k] = Pod{(double)x, (double)y, (double)vx, (double)vy, (double)a, nc, pa, cd, 100, false};
            }
            for (int k = 0; k < 4; k++) {
                string th;
                in >> tr.tx[k] >> tr.ty[k] >> th;
                tr.thr[k] = th == "S" ? SHIELD : th == "B" ? BOOSTV : stoi(th);
            }
            games.back().turns.push_back(tr);
        }
    }
    vector<int> models;
    for (int i = 2; i < argc; i++) models.push_back(atoi(argv[i]));
    if (models.empty()) models = {0, 1, 2};
    const int HS[4] = {1, 2, 4, 8};
    for (int m : models) {
        MODEL = m;
        double errR[4] = {0}, errH[4] = {0};
        long cnt[4] = {0};
        for (auto &g : games) {
            laps = g.laps; ncpN = g.n; totalCps = laps * ncpN;
            for (int i = 0; i < ncpN; i++) { cpx[i] = g.cx[i]; cpy[i] = g.cy[i]; }
            int prevR = -1, prevO = -1;
            for (size_t i = 1; i < g.turns.size(); i++) {
                const Turn &T0 = g.turns[i];
                // roles as the bot computes them
                State s;
                for (int k = 0; k < 4; k++) s.p[k] = T0.p[k];
                s.boost[0] = s.boost[1] = 1;
                for (size_t j = 0; j < i; j++) for (int k = 0; k < 4; k++) if (g.turns[j].thr[k] == BOOSTV) s.boost[k / 2] = 0;
                if (prevR < 0) racerIdx = progress(s.p[0]) >= progress(s.p[1]) ? 0 : 1;
                else racerIdx = progress(s.p[1 - prevR]) > progress(s.p[prevR]) + HYST ? 1 - prevR : prevR;
                if (prevO < 0) oppRacerIdx = progress(s.p[2]) >= progress(s.p[3]) ? 0 : 1;
                else oppRacerIdx = progress(s.p[3 - prevO]) > progress(s.p[2 + prevO]) + HYST ? 1 - prevO : prevO;
                prevR = racerIdx; prevO = oppRacerIdx;
                const Turn &Tp = g.turns[i - 1];
                for (int hi = 0; hi < 4; hi++) {
                    int H = HS[hi];
                    if (i + H >= g.turns.size() || g.turns[i + H].t != T0.t + H) continue;
                    State w = s;
                    for (int k = 0; k < 4; k++) w.p[k].hit = false;
                    if ((MODEL == 3 || MODEL == 4) && hi == 0) { CG_GAME = &g; CG_I = i; curRacerPlan = gaRacer(s, 2 + oppRacerIdx); }
                    for (int d = 0; d < H; d++) {
                        curPlanDepth = d;
                        const Turn &Td = g.turns[i + d];
                        for (int k = 0; k < 2; k++) {
                            double r; int t;
                            cmdToMove(w.p[k], Td.tx[k], Td.ty[k], Td.thr[k], r, t);
                            applyMove(w.p[k], r, t, w.boost[0]);
                        }
                        for (int k = 0; k < 2; k++) {
                            double r; int t;
                            oppMove(w, 2 + k, k, Tp.tx[2 + k], Tp.ty[2 + k], Tp.thr[2 + k], r, t);
                            applyMove(w.p[2 + k], r, t, w.boost[1]);
                        }
                        movePods(w);
                    }
                    const Turn &TH = g.turns[i + H];
                    for (int k = 0; k < 2; k++) {
                        double e = dist(w.p[2 + k].x, w.p[2 + k].y, TH.p[2 + k].x, TH.p[2 + k].y);
                        if (k == oppRacerIdx) errR[hi] += e; else errH[hi] += e;
                    }
                    cnt[hi]++;
                }
            }
        }
        printf("model %d:", m);
        for (int hi = 0; hi < 4; hi++) printf("  H%d racer %5.0f blocker %5.0f", HS[hi], errR[hi] / max(1L, cnt[hi]), errH[hi] / max(1L, cnt[hi]));
        printf("   (n=%ld)\n", cnt[0]);
    }
}
