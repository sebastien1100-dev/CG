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
static const char *NNW = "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";
int NN = 0; float NNS = 1.0f;
void loadNN() {
    if (!NN || !*NNW) { NN = 0; return; }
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
    return 1.0f / (1.0f + expf(-NNS * o));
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
    if (getenv("U_NNS")) NNS = atof(getenv("U_NNS"));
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
