// Ultimate Tic-Tac-Toe: perfect minimax on a single 3x3 grid (Wood), UCT MCTS on the full game.
#pragma GCC optimize("O3,inline")
#include <bits/stdc++.h>
#include <immintrin.h>
#pragma GCC target("popcnt,lzcnt,bmi,bmi2")
using namespace std;
using namespace std::chrono;

static bool WINM[512];
int SOLVER = 1;
int ROLL = 1, ROLLP = 100; double UCTC = 0.368, TSC = 1;
static inline uint32_t rng() { static uint32_t s = 88172645u; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

struct St {
    uint16_t b[2][9];
    uint16_t mw[2], closed;
    int8_t next, turn, winner;  // winner: -1 none, 0/1, 2 draw
    void init() { memset(this, 0, sizeof(*this)); next = -1; winner = -1; }
    int moves(uint8_t *out) const {  // encoded board*9+cell
        int n = 0;
        auto add = [&](int g) {
            uint16_t free = ~(b[0][g] | b[1][g]) & 511;
            while (free) { int c = __builtin_ctz(free); free &= free - 1; out[n++] = g * 9 + c; }
        };
        if (next >= 0 && !((closed >> next) & 1)) add(next);
        else for (int g = 0; g < 9; g++) if (!((closed >> g) & 1)) add(g);
        return n;
    }
    void play(int m) {
        int g = m / 9, c = m % 9, p = turn;
        b[p][g] |= 1 << c;
        if (WINM[b[p][g]]) { mw[p] |= 1 << g; closed |= 1 << g; }
        else if (((b[0][g] | b[1][g]) & 511) == 511) closed |= 1 << g;
        next = ((closed >> c) & 1) ? -1 : c;
        if (WINM[mw[p]]) winner = p;
        else if (closed == 511) {
            int a = __builtin_popcount(mw[0]), bb = __builtin_popcount(mw[1]);
            winner = a > bb ? 0 : bb > a ? 1 : 2;
        }
        turn ^= 1;
    }
};

struct Node {
    int first, nch;   // children indices
    int parent;
    uint8_t move;
    float w; int n;   // w from the perspective of the player who made `move`
    int8_t pr;        // solver: 1 proven win / -1 proven loss for the player who made `move`
    float mm;         // implicit minimax value for the player who made `move`
};
static const int MAXN = 3000000;
static Node pool[MAXN];
int pn;

static uint16_t WC[512];
static const int TBL = 1 << 20; static float INV[TBL], ISQ[TBL], SQLN[TBL];  // cells c (not in mask) such that mask | 1<<c is a win
static inline int selectBit(uint32_t m, int k) { return __builtin_ctz(_pdep_u32(1u << k, m)); }
int FAST = 1;
int rolloutSlow(St s) {
    uint8_t mv[81];
    while (s.winner < 0) {
        int n = s.moves(mv);
        int pick = mv[rng() % n];
        if (ROLL) {
            int p = s.turn, cand = -1;
            for (int i = 0; i < n; i++) {
                int g = mv[i] / 9, c = mv[i] % 9;
                if (WINM[s.b[p][g] | (1 << c)]) {
                    if (WINM[s.mw[p] | (1 << g)]) { cand = mv[i]; break; }
                    if (cand < 0 || (rng() & 1)) cand = mv[i];
                }
            }
            if (cand >= 0 && (rng() % 100) < ROLLP) pick = cand;
        }
        s.play(pick);
    }
    return s.winner;
}
int rollout(St s) {
    if (!FAST) return rolloutSlow(s);
    while (s.winner < 0) {
        int p = s.turn;
        uint16_t allowed = (s.next >= 0 && !((s.closed >> s.next) & 1)) ? (1 << s.next) : (~s.closed & 511);
        uint16_t fr[9];
        int total = 0, wtot = 0;
        uint16_t gw = WC[s.mw[p]] & allowed, wcell[9];
        int pick = -1;
        for (uint16_t a = allowed; a; a &= a - 1) {
            int g = __builtin_ctz(a);
            fr[g] = ~(s.b[0][g] | s.b[1][g]) & 511;
            total += __builtin_popcount(fr[g]);
            wcell[g] = ROLL ? (WC[s.b[p][g]] & fr[g]) : 0;
            if (wcell[g]) {
                if ((gw >> g) & 1) { pick = g * 9 + __builtin_ctz(wcell[g]); break; }
                wtot += __builtin_popcount(wcell[g]);
            }
        }
        if (pick < 0) {
            bool useW = wtot > 0;
            int k = (int)(((uint64_t)rng() * (uint32_t)(useW ? wtot : total)) >> 32);
            for (uint16_t a = allowed; a; a &= a - 1) {
                int g = __builtin_ctz(a);
                uint16_t m = useW ? wcell[g] : fr[g];
                int c = __builtin_popcount(m);
                if (k < c) { pick = g * 9 + selectBit(m, k); break; }
                k -= c;
            }
        }
        s.play(pick);
    }
    return s.winner;
}

// ---- static evaluation (EVAL=1 replaces the rollout)
int EVAL = 1; float EK = 4.768f, EK2 = 1.81f, ED = 2.0f, EW1 = 1.0f, EW2 = 4.0f, ETURN = -0.709f, EB = 0.516f, EF = 0.433f, ET = 0.93f;
static float PB[1 << 18];  // estimated chance that player 0 wins a small board, index b0<<9|b1
static const int LNS[8][3] = {{0,1,2},{3,4,5},{6,7,8},{0,3,6},{1,4,7},{2,5,8},{0,4,8},{2,4,6}};
void initEval() {
    for (int b0 = 0; b0 < 512; b0++) for (int b1 = 0; b1 < 512; b1++) {
        float v;
        if (b0 & b1) v = 0;
        else if (WINM[b0]) v = 1; else if (WINM[b1]) v = 0;
        else {
            float f[2] = {0, 0};
            for (int p = 0; p < 2; p++) {
                int me = p ? b1 : b0, op = p ? b0 : b1;
                for (auto &l : LNS) {
                    int lm = (1 << l[0]) | (1 << l[1]) | (1 << l[2]);
                    if (op & lm) continue;
                    int c = __builtin_popcount(me & lm);
                    f[p] += c == 0 ? 1.0f : c == 1 ? 1.0f + EW1 : 1.0f + EW1 + EW2;
                }
            }
            v = (f[0] + f[1]) > 0 ? f[0] / (f[0] + f[1] + ED) : 0;
        }
        PB[b0 << 9 | b1] = v;
    }
}
// learned table: chance to win a small board, one value per canonical non-terminal state (base-3 index,
// minimum over the 8 symmetries), in increasing order, 2 base-64 chars each; empty = use the formula
static const char *PBT = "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V0NrS0M8NtUQMnLlSYadMuQSTUh8QUP/LqK8K3A9NTMdEBRWOvPjM0MI3i7vgNRDch8BMOM69Z00Nm9/PA8m00CYApMLLLA6OG4H8Y00QBAdMB4V67009j7sN3Kw4M8e6WBDJs358Z8nH1KD437xIi00UXPkLf00NPPXNT7RLk00YVMa6QKA00PgRm8JNG94N4bk8BLwOW6xLJ000000MC0000000000000000I+00000000007kC24eQ3BQAPCKBP0000JZT36cekQoPZZPNM0000brNhT4NgO+NM00N300NbNgNy0000K2HTOn8o007a005d8GPz00Qg00Qe0000Ns00KV008MMnOz0000RL00PF00000000Dh00A/00Ax9M009o106DSu00T900RJLj00Lh4aL2sUd4fDXtaVMeMQj2ZsMnMAbzaaXfKjXvJYbRMeQaTXZ9QkFYhAZFY+TTOjLsKcgJMPKRI8RaUjPlLPRDH+NtNiX7afL+ZiIMZqOuIjPEKgMqJnIuN4QrUdOqOFPxMyM7KoNtU6Py7LOfAeOeN1EwMUNoDCMhef9XM96PMUN1MMLiLgLtO4OLMuQALp3T6TQW005K9ZLp4D63Nt004ANWA0O3PUJ1JkNL7UYQ008sLP7wKQ008RKA00000000000000009JLsT1UEKqQ2QfL400AgMkKHIV008MNGKpOXN+Oh00UpQr0000SUKS000000000000M100005k9iBa5TS6UnIGSNVG";
int LEARN = 1;
void loadLearned() {
    if (!LEARN || !*PBT) return;
    static const char *AL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/";
    int dec[128]; for (int i = 0; i < 64; i++) dec[(int)AL[i]] = i;
    int perm[8][9];
    for (int k = 0; k < 8; k++) for (int c = 0; c < 9; c++) {
        int r = c / 3, q = c % 3;
        for (int t = 0; t < k % 4; t++) { int nr = q, nq = 2 - r; r = nr; q = nq; }
        if (k >= 4) q = 2 - q;
        perm[k][c] = r * 3 + q;
    }
    static const int P3[9] = {1, 3, 9, 27, 81, 243, 729, 2187, 6561};
    auto idx = [&](int b0, int b1, int k) { int v = 0; for (int c = 0; c < 9; c++) v += P3[perm[k][c]] * ((b0 >> c & 1) ? 1 : (b1 >> c & 1) ? 2 : 0); return v; };
    auto nonterm = [&](int b0, int b1) { return !(b0 & b1) && !WINM[b0] && !WINM[b1] && (b0 | b1) != 511; };
    static int rankOf[19683]; static float val[19683];
    // canonical states in increasing index order
    int nk = 0;
    for (int i = 0; i < 19683; i++) {
        int b0 = 0, b1 = 0, x = i;
        for (int c = 0; c < 9; c++) { int d = x % 3; x /= 3; if (d == 1) b0 |= 1 << c; else if (d == 2) b1 |= 1 << c; }
        if (!nonterm(b0, b1)) continue;
        int mn = i; for (int k = 0; k < 8; k++) mn = min(mn, idx(b0, b1, k));
        if (mn == i) { rankOf[i] = nk; val[nk] = (dec[(int)PBT[2 * nk]] * 64 + dec[(int)PBT[2 * nk + 1]]) / 4095.0f; nk++; }
    }
    for (int b0 = 0; b0 < 512; b0++) for (int b1 = 0; b1 < 512; b1++) {
        if (!nonterm(b0, b1)) continue;
        int mn = 1 << 30; for (int k = 0; k < 8; k++) mn = min(mn, idx(b0, b1, k));
        PB[b0 << 9 | b1] = val[rankOf[mn]];
    }
}
float PBx(int b0, int b1, int p) {  // chance player p wins this small board
    return p == 0 ? PB[b0 << 9 | b1] : PB[b1 << 9 | b0];
}
// value in [0,1] for player 0
// learned macro-level model: x = sum W[i] * feature[i] (player 0 perspective)
const int NF = 10;
float W[NF] = {1.0666f, 2.1197f, 0.2224f, 0.5770f, 0.0490f, -0.1672f, 0.6914f, 2.6603f, 1.9362f, 2.5247f};
int LEARNW = 0; float WS = 1.0f;
void features(const St &s, float *f) {
    float P[2][9];
    for (int g = 0; g < 9; g++) {
        if ((s.mw[0] >> g) & 1) { P[0][g] = 1; P[1][g] = 0; }
        else if ((s.mw[1] >> g) & 1) { P[0][g] = 0; P[1][g] = 1; }
        else if ((s.closed >> g) & 1) { P[0][g] = P[1][g] = 0; }
        else { P[0][g] = PBx(s.b[0][g], s.b[1][g], 0); P[1][g] = PBx(s.b[0][g], s.b[1][g], 1); }
    }
    float nl0 = 1, nl1 = 1, two0 = 0, two1 = 0;
    for (auto &l : LNS) {
        float a0 = P[0][l[0]], b0 = P[0][l[1]], c0 = P[0][l[2]];
        float a1 = P[1][l[0]], b1 = P[1][l[1]], c1 = P[1][l[2]];
        nl0 *= 1 - a0 * b0 * c0; nl1 *= 1 - a1 * b1 * c1;
        two0 += a0 * b0 * (1 - c1) + a0 * c0 * (1 - b1) + b0 * c0 * (1 - a1);
        two1 += a1 * b1 * (1 - c0) + a1 * c1 * (1 - b0) + b1 * c1 * (1 - a0);
    }
    float sgn = s.turn == 0 ? 1.0f : -1.0f;
    int p = s.turn;
    bool freeMove = !(s.next >= 0 && !((s.closed >> s.next) & 1));
    uint16_t allowed = freeMove ? (~s.closed & 511) : (1 << s.next);
    float canWin = 0;
    for (uint16_t a = allowed; a; a &= a - 1) {
        int g = __builtin_ctz(a);
        if (WC[s.b[p][g]] & ~(s.b[0][g] | s.b[1][g]) & 511) { canWin = 1; break; }
    }
    float sum = 0; for (int g = 0; g < 9; g++) sum += P[0][g] - P[1][g];
    f[0] = (1 - nl0) - (1 - nl1);
    f[1] = sum / 9;
    f[2] = sgn;
    f[3] = sgn * (freeMove ? 1.0f : 0.0f);
    f[4] = sgn * canWin;
    f[5] = freeMove ? 0.0f : sgn * (P[p][s.next] - P[p ^ 1][s.next]);
    f[6] = P[0][4] - P[1][4];
    f[7] = (P[0][0] + P[0][2] + P[0][6] + P[0][8] - P[1][0] - P[1][2] - P[1][6] - P[1][8]) / 4;
    f[8] = (P[0][1] + P[0][3] + P[0][5] + P[0][7] - P[1][1] - P[1][3] - P[1][5] - P[1][7]) / 4;
    f[9] = (two0 - two1) / 8;
}
// ---- small value network: input from the side to move's point of view, output = its chance to win
const int NI = 196, NH = 32;
static float W1[NI][NH], B1[NH], W2[NH], B2;
static const char *NNW = "";
int NN = 1;
void loadNN() {
    if (!*NNW) { NN = 0; return; }
    static const char *AL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/";
    int dec[128]; for (int i = 0; i < 64; i++) dec[(int)AL[i]] = i;
    const char *p = NNW;
    auto rd = [&]() { int v = dec[(int)p[0]] << 12 | dec[(int)p[1]] << 6 | dec[(int)p[2]]; p += 3; return (v - (1 << 17)) / 4096.0f; };
    for (int i = 0; i < NI; i++) for (int j = 0; j < NH; j++) W1[i][j] = rd();
    for (int j = 0; j < NH; j++) B1[j] = rd();
    for (int j = 0; j < NH; j++) W2[j] = rd();
    B2 = rd();
}
// sparse cell inputs (indices) + 34 dense inputs at offset 162
void nnInput(const St &s, int *sp, int &ns, float *dn) {
    int me = s.turn, op = me ^ 1;
    ns = 0;
    for (int g = 0; g < 9; g++) {
        for (uint16_t m = s.b[me][g]; m; m &= m - 1) sp[ns++] = g * 9 + __builtin_ctz(m);
        for (uint16_t m = s.b[op][g]; m; m &= m - 1) sp[ns++] = 81 + g * 9 + __builtin_ctz(m);
    }
    float Pm[9], Po[9], sm = 0, so = 0;
    for (int g = 0; g < 9; g++) {
        if ((s.mw[me] >> g) & 1) { Pm[g] = 1; Po[g] = 0; }
        else if ((s.mw[op] >> g) & 1) { Pm[g] = 0; Po[g] = 1; }
        else if ((s.closed >> g) & 1) { Pm[g] = Po[g] = 0; }
        else { Pm[g] = PB[s.b[me][g] << 9 | s.b[op][g]]; Po[g] = PB[s.b[op][g] << 9 | s.b[me][g]]; }
        sm += Pm[g]; so += Po[g];
        dn[g] = Pm[g]; dn[9 + g] = Po[g]; dn[18 + g] = 0;
    }
    bool freeMove = !(s.next >= 0 && !((s.closed >> s.next) & 1));
    if (!freeMove) dn[18 + s.next] = 1;
    dn[27] = freeMove ? 1 : 0;
    float nm = 1, no = 1, tm = 0, to = 0;
    for (auto &l : LNS) {
        float a = Pm[l[0]], b = Pm[l[1]], c = Pm[l[2]], x = Po[l[0]], y = Po[l[1]], z = Po[l[2]];
        nm *= 1 - a * b * c; no *= 1 - x * y * z;
        tm += a * b * (1 - z) + a * c * (1 - y) + b * c * (1 - x);
        to += x * y * (1 - c) + x * z * (1 - b) + y * z * (1 - a);
    }
    dn[28] = 1 - nm; dn[29] = 1 - no; dn[30] = tm / 8; dn[31] = to / 8; dn[32] = sm / 9; dn[33] = so / 9;
}
float nnValue(const St &s) {  // for the side to move
    int sp[81]; int ns; float dn[34];
    nnInput(s, sp, ns, dn);
    float h[NH];
    for (int j = 0; j < NH; j++) h[j] = B1[j];
    for (int k = 0; k < ns; k++) { const float *w = W1[sp[k]]; for (int j = 0; j < NH; j++) h[j] += w[j]; }
    for (int d = 0; d < 34; d++) { float x = dn[d]; if (x == 0) continue; const float *w = W1[162 + d]; for (int j = 0; j < NH; j++) h[j] += x * w[j]; }
    float o = B2;
    for (int j = 0; j < NH; j++) o += W2[j] * (h[j] > 0 ? h[j] : 0);
    return 1.0f / (1.0f + expf(-o));
}
float evaluate(const St &s) {
    if (NN) { float v = nnValue(s); return s.turn == 0 ? v : 1 - v; }
    if (LEARNW) {
        float f[NF]; features(s, f);
        float x = 0; for (int i = 0; i < NF; i++) x += W[i] * f[i];
        return 1.0f / (1.0f + expf(-WS * x));
    }
    float P[2][9];
    float sum0 = 0, sum1 = 0;
    for (int g = 0; g < 9; g++) {
        if ((s.mw[0] >> g) & 1) { P[0][g] = 1; P[1][g] = 0; }
        else if ((s.mw[1] >> g) & 1) { P[0][g] = 0; P[1][g] = 1; }
        else if ((s.closed >> g) & 1) { P[0][g] = P[1][g] = 0; }
        else { P[0][g] = PBx(s.b[0][g], s.b[1][g], 0); P[1][g] = PBx(s.b[0][g], s.b[1][g], 1); }
        sum0 += P[0][g]; sum1 += P[1][g];
    }
    float nl0 = 1, nl1 = 1;
    for (auto &l : LNS) {
        nl0 *= 1 - P[0][l[0]] * P[0][l[1]] * P[0][l[2]];
        nl1 *= 1 - P[1][l[0]] * P[1][l[1]] * P[1][l[2]];
    }
    float tb = ETURN;  // bonus for the side to move
    if (EB != 0 || EF != 0) {
        int p = s.turn;
        bool freeMove = !(s.next >= 0 && !((s.closed >> s.next) & 1));
        uint16_t allowed = freeMove ? (~s.closed & 511) : (1 << s.next);
        if (freeMove) tb += EF;
        for (uint16_t a = allowed; a; a &= a - 1) {
            int g = __builtin_ctz(a);
            if (WC[s.b[p][g]] & ~(s.b[0][g] | s.b[1][g]) & 511) { tb += EB; break; }
        }
    }
    float x = EK * ((1 - nl0) - (1 - nl1)) + EK2 * (sum0 - sum1) / 9 + (s.turn == 0 ? tb : -tb);
    if (ET != 0) {  // two boards of a macro line held, third still open
        float t = 0;
        for (auto &l : LNS) {
            float a0 = P[0][l[0]], b0 = P[0][l[1]], c0 = P[0][l[2]], a1 = P[1][l[0]], b1 = P[1][l[1]], c1 = P[1][l[2]];
            t += a0 * b0 * (1 - c1) + a0 * c0 * (1 - b1) + b0 * c0 * (1 - a1) - a1 * b1 * (1 - c0) - a1 * c1 * (1 - b0) - b1 * c1 * (1 - a0);
        }
        x += ET * t / 8;
    }
    return 1.0f / (1.0f + expf(-x));
}

float IMB = 0.659f;
float lastRootQ = 0.5f;
int R = 0; bool haveTree = false; int REUSE = 1;
void advance(int m) {  // move the root down the tree after a move is played
    if (!haveTree) return;
    Node &nd = pool[R];
    for (int i = 0; i < nd.nch; i++) if (pool[nd.first + i].move == m) { R = nd.first + i; pool[R].parent = -1; return; }
    haveTree = false;
}
int mcts(const St &root, double ms, steady_clock::time_point t0, long long &its) {
    if (!REUSE || !haveTree || pn > MAXN / 2) { pn = 1; R = 0; pool[0] = {-1, 0, -1, 255, 0, 0}; }
    haveTree = true;
    uint8_t mv[81];
    its = 0;
    while (true) {
        if ((its & 63) == 0 && duration<double, milli>(steady_clock::now() - t0).count() > ms) break;
        if (pn > MAXN - 100) break;
        its++;
        St s = root;
        int cur = R;
        // selection
        while (pool[cur].nch > 0) {
            Node &nd = pool[cur];
            float cl = UCTC * (nd.n + 1 < TBL ? SQLN[nd.n + 1] : sqrtf(logf((float)nd.n + 1)));
            int best = -1; float bv = -1e9f;
            for (int i = 0; i < nd.nch; i++) {
                Node &ch = pool[nd.first + i];
                if (SOLVER && ch.pr) {
                    if (ch.pr > 0) { best = nd.first + i; break; }
                    if (bv < -1e8f) { bv = -1e8f + 1; best = nd.first + i; }
                    continue;
                }
                if (ch.n == 0) { best = nd.first + i; break; }
                float q = ch.n < TBL ? ch.w * INV[ch.n] : ch.w / ch.n;
                if (IMB > 0) q = (1 - IMB) * q + IMB * ch.mm;
                float v = q + (ch.n < TBL ? cl * ISQ[ch.n] : cl / sqrtf((float)ch.n));
                if (v > bv) { bv = v; best = nd.first + i; }
            }
            cur = best;
            s.play(pool[cur].move);
            if (s.winner >= 0) break;
        }
        // expansion
        if (s.winner < 0 && pool[cur].nch == 0 && (pool[cur].n > 0 || cur == R)) {
            int n = s.moves(mv);
            pool[cur].first = pn; pool[cur].nch = n;
            for (int i = 0; i < n; i++) pool[pn++] = {-1, 0, cur, mv[i], 0, 0};
            cur = pool[cur].first + rng() % n;
            s.play(pool[cur].move);
        }
        if (SOLVER && s.winner >= 0 && s.winner != 2) {
            int mover = s.turn ^ 1;
            pool[cur].pr = s.winner == mover ? 1 : -1;
            // propagate proofs up the tree
            for (int x = pool[cur].parent, y = cur; x >= 0 && y != R; y = x, x = pool[x].parent) {
                Node &nx = pool[x];
                int8_t np = 0;
                bool allLoss = true;
                for (int i = 0; i < nx.nch; i++) {
                    int8_t p = pool[nx.first + i].pr;
                    if (p > 0) { np = -1; break; }
                    if (p >= 0) allLoss = false;
                }
                if (!np && allLoss) np = 1;
                if (!np || nx.pr == np) break;
                nx.pr = np;
                if (x == R) break;
            }
        }
        float v0;  // reward for player 0
        if (s.winner >= 0) v0 = s.winner == 0 ? 1.0f : s.winner == 1 ? 0.0f : 0.5f;
        else if (EVAL) v0 = evaluate(s);
        else { int w = rollout(s); v0 = w == 0 ? 1.0f : w == 1 ? 0.0f : 0.5f; }
        // backprop: node's move was made by player (turn before move)
        for (int x = cur; x >= 0; x = pool[x].parent) {
            pool[x].n++;
            if (x == R) break;
            // who made pool[x].move? reconstruct: depth parity relative to root.turn
            // store via sign trick below
        }
        // second pass for rewards with parity
        int depth = 0; for (int x = cur; x != R; x = pool[x].parent) depth++;
        int x = cur;
        for (int d = depth; d > 0; d--, x = pool[x].parent) {
            int mover = (root.turn + d - 1) & 1;
            pool[x].w += mover == 0 ? v0 : 1.0f - v0;
            if (IMB > 0) {
                Node &nx = pool[x];
                if (nx.nch == 0 || x == cur) nx.mm = mover == 0 ? v0 : 1.0f - v0;
                else {
                    float bm = -1;
                    for (int i = 0; i < nx.nch; i++) {
                        Node &c = pool[nx.first + i];
                        float cv = c.pr > 0 ? 1.0f : c.pr < 0 ? 0.0f : c.n > 0 ? c.mm : -1;
                        if (cv > bm) bm = cv;
                    }
                    if (bm >= 0) nx.mm = 1 - bm;
                }
            }
        }
    }
    int best = -1, bn = -1;
    for (int i = 0; i < pool[R].nch; i++) { Node &ch = pool[pool[R].first + i]; if (SOLVER && ch.pr > 0) { lastRootQ = 1; return ch.move; } }
    for (int i = 0; i < pool[R].nch; i++) { Node &ch = pool[pool[R].first + i]; int sc = (SOLVER && ch.pr < 0) ? -1 : ch.n; if (sc > bn) { bn = sc; best = ch.move; lastRootQ = ch.n ? ch.w / ch.n : 0.5f; } }
    return best;
}

// ---- Wood: single 3x3 grid, perfect play
int ttt[9];  // 0 empty, 1 me, 2 opp
static const int LN[8][3] = {{0,1,2},{3,4,5},{6,7,8},{0,3,6},{1,4,7},{2,5,8},{0,4,8},{2,4,6}};
int tttWin() { for (auto &l : LN) if (ttt[l[0]] && ttt[l[0]] == ttt[l[1]] && ttt[l[1]] == ttt[l[2]]) return ttt[l[0]]; return 0; }
int negamax(int p, int &bm) {
    int w = tttWin(); if (w) return w == p ? 10 : -10;
    int best = -100; bool any = false;
    for (int i = 0; i < 9; i++) if (!ttt[i]) {
        any = true; ttt[i] = p; int dummy; int v = -negamax(3 - p, dummy); ttt[i] = 0;
        if (v > best) { best = v; bm = i; }
    }
    return any ? best : 0;
}

int main() {
    for (int m = 0; m < 512; m++) { WINM[m] = false; for (auto &l : LN) if ((m >> l[0] & 1) && (m >> l[1] & 1) && (m >> l[2] & 1)) WINM[m] = true; }
    for (int m = 0; m < 512; m++) { WC[m] = 0; for (int c = 0; c < 9; c++) if (!((m >> c) & 1) && WINM[m | (1 << c)]) WC[m] |= 1 << c; }
    for (int i = 1; i < TBL; i++) { INV[i] = 1.0f / i; ISQ[i] = 1.0f / sqrtf((float)i); SQLN[i] = sqrtf(logf((float)i)); }
    if (getenv("U_SOLVER")) SOLVER = atoi(getenv("U_SOLVER"));
    if (getenv("U_FAST")) FAST = atoi(getenv("U_FAST"));
    if (getenv("U_ROLL")) ROLL = atoi(getenv("U_ROLL"));
    if (getenv("U_ROLLP")) ROLLP = atoi(getenv("U_ROLLP"));
    if (getenv("U_REUSE")) REUSE = atoi(getenv("U_REUSE"));
    if (getenv("U_TS")) TSC = atof(getenv("U_TS"));
    if (getenv("U_C")) UCTC = atof(getenv("U_C"));
    if (getenv("U_EVAL")) EVAL = atoi(getenv("U_EVAL"));
    if (getenv("U_EK")) EK = atof(getenv("U_EK"));
    if (getenv("U_EK2")) EK2 = atof(getenv("U_EK2"));
    if (getenv("U_ED")) ED = atof(getenv("U_ED"));
    if (getenv("U_EW1")) EW1 = atof(getenv("U_EW1"));
    if (getenv("U_EW2")) EW2 = atof(getenv("U_EW2"));
    if (getenv("U_ETURN")) ETURN = atof(getenv("U_ETURN"));
    if (getenv("U_EB")) EB = atof(getenv("U_EB"));
    if (getenv("U_ET")) ET = atof(getenv("U_ET"));
    if (getenv("U_IMB")) IMB = atof(getenv("U_IMB"));
    if (getenv("U_EF")) EF = atof(getenv("U_EF"));
    if (getenv("U_LEARNW")) LEARNW = atoi(getenv("U_LEARNW"));
    if (getenv("U_WS")) WS = atof(getenv("U_WS"));
    if (getenv("U_LEARN")) LEARN = atoi(getenv("U_LEARN"));
    if (getenv("U_NN")) NN = atoi(getenv("U_NN"));
    initEval();
    loadLearned();
    loadNN();
    St st; st.init();
    int turnNo = 0; bool ultimate = false;
    while (true) {
        int orow, ocol; if (!(cin >> orow >> ocol)) return 0;
        auto t0 = steady_clock::now();
        int n; cin >> n; vector<pair<int,int>> va(n);
        for (auto &v : va) cin >> v.first >> v.second;
        if (turnNo == 0) { ultimate = false; for (auto &v : va) if (v.first > 2 || v.second > 2) ultimate = true; if (n == 81) ultimate = true; }
        if (!ultimate) {
            if (orow >= 0) ttt[orow * 3 + ocol] = 2;
            int bm = va[0].first * 3 + va[0].second; negamax(1, bm);
            ttt[bm] = 1;
            cout << bm / 3 << " " << bm % 3 << endl;
        } else {
            if (orow >= 0) {
                st.turn = 1;  // the opponent is player 1
                if (turnNo == 0) { /* opponent started: we are second */ }
                int g = (orow / 3) * 3 + ocol / 3, c = (orow % 3) * 3 + ocol % 3;
                st.play(g * 9 + c);  // turn flips to 0 (us)
                advance(g * 9 + c);
            }
            st.turn = 0;
            long long its;
            int m = mcts(st, (turnNo == 0 ? 900 : 90) * TSC, t0, its);
            int g = m / 9, c = m % 9;
            int r = (g / 3) * 3 + c / 3, col = (g % 3) * 3 + c % 3;
            bool ok = false; for (auto &v : va) if (v.first == r && v.second == col) ok = true;
            if (!ok) {  // safety: our state disagrees with the referee
                cerr << "desync" << endl;
                r = va[0].first; col = va[0].second; g = (r / 3) * 3 + col / 3; c = (r % 3) * 3 + col % 3; m = g * 9 + c;
            }
            cerr << "its=" << its << " nodes=" << pn << " rootn=" << pool[R].n << endl;
            st.play(m);
            advance(m);
            cout << r << " " << col << endl;
        }
        turnNo++;
    }
}
