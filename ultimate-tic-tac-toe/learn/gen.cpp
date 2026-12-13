// Self-play data generator: counts, for every small-board state (b0,b1),
// how often player 0 / player 1 / nobody ends up winning that board.
#define main bot_main
#include "../uttt.cpp"
#undef main
static uint64_t cnt[1 << 18][3];
int main(int argc, char **argv) {
    int games = atoi(argv[1]); double ms = atof(argv[2]); uint32_t seed = atoi(argv[3]);
    const char *out = argv[4];
    const char *fout = argc > 5 ? argv[5] : nullptr;  // optional: features + outcome per position
    FILE *ff = fout ? fopen(fout, "wb") : nullptr;
    for (int m = 0; m < 512; m++) { WINM[m] = false; for (auto &l : LN) if ((m >> l[0] & 1) && (m >> l[1] & 1) && (m >> l[2] & 1)) WINM[m] = true; }
    for (int m = 0; m < 512; m++) { WC[m] = 0; for (int c = 0; c < 9; c++) if (!((m >> c) & 1) && WINM[m | (1 << c)]) WC[m] |= 1 << c; }
    for (int i = 1; i < TBL; i++) { INV[i] = 1.0f / i; ISQ[i] = 1.0f / sqrtf((float)i); SQLN[i] = sqrtf(logf((float)i)); }
    if (getenv("U_C")) UCTC = atof(getenv("U_C"));
    if (getenv("U_NN")) NN = atoi(getenv("U_NN"));
    initEval();
    loadLearned();
    loadNN();
    if (getenv("PB_OUT")) { FILE *pf = fopen(getenv("PB_OUT"), "wb"); fwrite(PB, sizeof(PB), 1, pf); fclose(pf); }
    const char *rout = getenv("REC_OUT");  // raw positions: state, outcome and search value (player 0 view)
    FILE *rf = rout ? fopen(rout, "wb") : nullptr;
    REUSE = 0;
    mt19937 gen(seed);
    uint8_t mv[81];
    for (int gi = 0; gi < games; gi++) {
        St st; st.init();
        vector<array<int, 3>> seen;
        vector<array<float, NF>> feats;
        struct Rec { uint16_t b[18]; int8_t next, turn, pad[2]; float y, q; };
        vector<Rec> recs;
        for (int g = 0; g < 9; g++) seen.push_back({g, 0, 0});
        int nrand = 2 + gen() % 5, ply = 0;
        while (st.winner < 0) {
            int m;
            if (ply < nrand) { int n = st.moves(mv); m = mv[gen() % n]; }
            else {
                long long its; m = mcts(st, ms, steady_clock::now(), its);
                if (rf) { Rec r; memcpy(r.b, st.b, 36); r.next = st.next; r.turn = st.turn; r.pad[0] = r.pad[1] = 0; r.y = 0; r.q = st.turn == 0 ? lastRootQ : 1 - lastRootQ; recs.push_back(r); }
            }
            st.play(m);
            if (ff && ply >= nrand && st.winner < 0) { array<float, NF> f; features(st, f.data()); feats.push_back(f); }
            int g = m / 9;
            seen.push_back({g, st.b[0][g], st.b[1][g]});
            ply++;
        }
        if (rf) {
            float y = st.winner == 0 ? 1.0f : st.winner == 1 ? 0.0f : 0.5f;
            for (auto &r : recs) { r.y = y; fwrite(&r, sizeof(Rec), 1, rf); }
        }
        if (ff) {
            float y = st.winner == 0 ? 1.0f : st.winner == 1 ? 0.0f : 0.5f;
            for (auto &f : feats) { fwrite(f.data(), sizeof(float), NF, ff); fwrite(&y, sizeof(float), 1, ff); }
        }
        for (auto &e : seen) {
            int g = e[0], o = (st.mw[0] >> g & 1) ? 0 : (st.mw[1] >> g & 1) ? 1 : 2;
            cnt[e[1] << 9 | e[2]][o]++;
            cnt[e[2] << 9 | e[1]][o == 2 ? 2 : 1 - o]++;  // color swap
        }
        if ((gi + 1) % 500 == 0) {
            FILE *f = fopen(out, "wb"); fwrite(cnt, sizeof(cnt), 1, f); fclose(f);
            fprintf(stderr, "%d games\n", gi + 1);
        }
    }
    FILE *f = fopen(out, "wb"); fwrite(cnt, sizeof(cnt), 1, f); fclose(f);
    if (ff) fclose(ff);
    if (rf) fclose(rf);
}
