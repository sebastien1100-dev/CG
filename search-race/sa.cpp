// sa.cpp MAPIDX SECONDS [INIT_MS] [IN_FILE] : whole-race optimisation for one map of maps.txt.
// Initial sequence: IN_FILE (one line "rot,thr ...") if given and readable, else the online search at INIT_MS per turn.
// Then simulated annealing on window mutations, objective = exact finishing time. Prints "title time" and the sequence.
#define NOMAIN
#include "bot.cpp"

static const int MAXT = 600;
int R[MAXT], T[MAXT];
Car start;

// simulate from turn t0 (state st) to the end; returns finishing time or 1000+penalty
static double finishFrom(Car c, int t0, Car *states) {
    for (int t = t0; t < MAXT; t++) {
        if (states) states[t] = c;
        step(c, R[t], T[t], t);
        if (c.cur >= TOTAL) return c.fin;
    }
    return 1000 + (TOTAL - c.cur) * 10;
}

int main(int argc, char **argv) {
    initTables();
    int idx = atoi(argv[1]); double secs = atof(argv[2]);
    double initMs = argc > 3 ? atof(argv[3]) : 45;
    W_ANG = 20;
    if (getenv("SR_WANG")) W_ANG = atof(getenv("SR_WANG"));
    if (getenv("SR_WNEXT")) W_NEXT = atof(getenv("SR_WNEXT"));
    if (getenv("SR_NEXTR")) NEXT_R = atof(getenv("SR_NEXTR"));
    if (getenv("SR_DEPTH")) DEPTH = atoi(getenv("SR_DEPTH"));
    if (getenv("SR_ISEED")) for (int k = atoi(getenv("SR_ISEED")) * 7919; k > 0; k--) rng();
    ifstream in("maps.txt"); string line, title;
    for (int i = 0; i < idx && getline(in, line); i++) {}
    stringstream ss(line); string ist; ss >> title >> ist; string rest; getline(ss, rest);
    vector<pair<int,int>> m; { stringstream s2(rest); string tok; while (getline(s2, tok, ';')) { stringstream s3(tok); int x, y; s3 >> x >> y; m.push_back({x, y}); } }
    NCP = m.size(); TOTAL = NCP * 3;
    for (int i = 0; i < TOTAL; i++) { cpx[i] = m[(i + 1) % NCP].first; cpy[i] = m[(i + 1) % NCP].second; }
    start.x = m[0].first; start.y = m[0].second; start.vx = start.vy = 0; start.cur = 0; start.fin = 0;
    start.ang = (int)lround(atan2(m[1].second - m[0].second, m[1].first - m[0].first) * 180 / PI); start.ang = ((start.ang % 360) + 360) % 360;
    for (int t = 0; t < MAXT; t++) { R[t] = 0; T[t] = 200; }
    bool loaded = false;
    if (argc > 4) {
        ifstream f(argv[4]); string seq;
        if (f && getline(f, seq) && !seq.empty()) {
            stringstream s4(seq); string tok; int t = 0;
            while (s4 >> tok && t < MAXT) { int r, th; if (sscanf(tok.c_str(), "%d,%d", &r, &th) == 2) { R[t] = r; T[t] = th; t++; } }
            loaded = t > 0;
        }
    }
    if (!loaded) {
        Car c = start; haveBest = false;
        for (int t = 0; t < MAXT && c.cur < TOTAL; t++) {
            Sol s = search(c, t, initMs);
            R[t] = s.rot[0]; T[t] = s.thr[0];
            step(c, R[t], T[t], t);
        }
    }
    static Car st[MAXT + 1];
    double cur = finishFrom(start, 0, st);
    double init = cur, bestv = cur;
    int bR[MAXT], bT[MAXT]; memcpy(bR, R, sizeof R); memcpy(bT, T, sizeof T);
    auto t0 = steady_clock::now();
    long it = 0;
    double T0 = getenv("SR_T0") ? atof(getenv("SR_T0")) : 0.3, T1 = 0.003;
    if (getenv("SR_SEED")) for (int k = atoi(getenv("SR_SEED")) * 7919; k > 0; k--) rng();
    int nR[16], nT[16];
    while (true) {
        double el;
        if ((it & 255) == 0) { el = duration<double>(steady_clock::now() - t0).count(); if (el > secs) break; }
        it++;
        el = duration<double>(steady_clock::now() - t0).count();
        double temp = T0 * pow(T1 / T0, el / secs);
        int end = min(MAXT - 1, (int)cur + 1);
        int L = 1 + rng() % 6;
        int a = rng() % max(1, end - L + 1);
        for (int k = 0; k < L; k++) {
            nR[k] = R[a + k]; nT[k] = T[a + k];
            int kind = rng() % 4;
            if (kind == 0) R[a + k] = max(-18, min(18, R[a + k] + (int)(rng() % 7) - 3));
            else if (kind == 1) T[a + k] = max(0, min(200, T[a + k] + (int)(rng() % 81) - 40));
            else if (kind == 2) R[a + k] = (int)(rng() % 37) - 18;
            else T[a + k] = rng() & 1 ? 200 : (int)(rng() % 201);
        }
        double v = finishFrom(st[a], a, nullptr);
        if (v <= cur || rnd01() < exp((cur - v) / temp)) {
            cur = v;
            finishFrom(st[a], a, st);
            if (cur < bestv) { bestv = cur; memcpy(bR, R, sizeof R); memcpy(bT, T, sizeof T); }
        } else {
            for (int k = 0; k < L; k++) { R[a + k] = nR[k]; T[a + k] = nT[k]; }
        }
    }
    memcpy(R, bR, sizeof R); memcpy(T, bT, sizeof T);
    double fin = finishFrom(start, 0, nullptr);
    fprintf(stderr, "%s init %.3f -> %.3f (%ld it)\n", title.c_str(), init, fin, it);
    printf("%s %.4f\n", title.c_str(), fin);
    int n = (int)fin + 1;
    for (int t = 0; t < n; t++) printf("%d,%d ", R[t], T[t]);
    printf("\n");
}
