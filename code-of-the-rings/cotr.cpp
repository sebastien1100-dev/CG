// Code of the Rings: beam search over the rune states. A step prints one letter (move + adjust + '.')
// or a repeated pattern with a counting loop: counter cell C, pattern letters in cells next to C,
// body = visit the letters, come back to C, decrement; '[' body ']' runs while C is not a space.
#include <bits/stdc++.h>
using namespace std;

static const int NC = 30, NA = 27;
int W = 300, LW = 40, CR = 6;
string S; int n;
static inline int val(char c) { return c == ' ' ? 0 : c - 'A' + 1; }

struct Node { int parent; string frag; };
vector<Node> arena;
struct State { array<uint8_t, NC> c; int pos, cost, steps, node; uint64_t h; int key; };
int HOR = 6, WC = 1, WE = 1, PRE = 3, UNR = 8, LWD = 6;

static inline int mvd(int a, int b) { int d = ((b - a) % NC + NC) % NC; return d <= NC - d ? d : d - NC; }
static inline int adj(int a, int b) { int d = ((b - a) % NA + NA) % NA; return d <= NA - d ? d : d - NA; }
static inline void emitMove(string &s, int d) { if (d > 0) s.append(d, '>'); else s.append(-d, '<'); }
static inline void emitAdj(string &s, int d) { if (d > 0) s.append(d, '+'); else s.append(-d, '-'); }
uint64_t ZC[NC][NA], ZP[NC];
static void initZ() { mt19937_64 g(12345); for (int i = 0; i < NC; i++) { ZP[i] = g(); for (int v = 0; v < NA; v++) ZC[i][v] = g(); } }
static uint64_t hashOf(const State &s) {
    uint64_t h = ZP[s.pos];
    for (int i = 0; i < NC; i++) h ^= ZC[i][s.c[i]];
    return h;
}

// number of terms of the run S[i], S[i+st], ... equal to v, v+d, v+2d (mod 27) that ends just before the value
// reaches space (so a loop [. (q suffix letters) d-step ] prints it exactly); each term may be followed by a fixed
// suffix of q letters (S[i+1..i+q]). Returns the number of terms, 0 if it does not end exactly at the space.
// po = position of the run letter inside a term (0: letter then suffix, q: prefix then letter)
static int rampTerms(int i, int d, int q, int lim, int po = 0) {
    if (i + po >= lim) return 0;
    int v = val(S[i + po]); if (v == 0) return 0;
    int stp = 1 + q, t = 0, x = v;
    while (x != 0) {
        int j = i + t * stp; if (j + stp > lim) return 0;
        for (int u = 0; u < stp; u++) {
            if (u == po) { if (val(S[j + u]) != x) return 0; }
            else if (S[j + u] != S[i + u]) return 0;
        }
        t++; x = ((x + d) % NA + NA) % NA;
    }
    return t;
}
static int rampLen(int i, int d, int lim) { return rampTerms(i, d, 0, lim); }
vector<vector<State>> beams;
vector<unordered_map<uint64_t, int>> seen;

static void pushH(int i, State &st, const string &frag, int parentNode);
static void push(int i, State &st, const string &frag, int parentNode) {
    if (st.steps > 4000) return;
    st.h = hashOf(st);
    pushH(i, st, frag, parentNode);
}
static void pushH(int i, State &st, const string &frag, int parentNode) {
    auto &mp = seen[i];
    auto it = mp.find(st.h);
    if (it != mp.end()) {
        State &o = beams[i][it->second];
        if (o.cost <= st.cost) return;
        arena.push_back({parentNode, frag}); st.node = arena.size() - 1; o = st; return;
    }
    arena.push_back({parentNode, frag}); st.node = arena.size() - 1;
    mp[st.h] = beams[i].size(); beams[i].push_back(st);
}

// set the cells listed (cell, value) starting at pos along one sweep direction, ending at endCell.
// Returns the cost; builds the code only when code != nullptr.
static int setCellsDir(const State &s, vector<pair<int,int>> w, int endCell, int dir, string *code) {
    sort(w.begin(), w.end(), [&](auto &a, auto &b) {
        int da = ((a.first - s.pos) % NC + NC) % NC, db = ((b.first - s.pos) % NC + NC) % NC;
        if (dir) { da = (NC - da) % NC; db = (NC - db) % NC; }
        return da < db; });
    stable_partition(w.begin(), w.end(), [&](auto &a) { return a.first != endCell; });
    int cost = 0, p = s.pos;
    for (auto &x : w) {
        int md = mvd(p, x.first), ad = adj(s.c[x.first], x.second);
        cost += abs(md) + abs(ad);
        if (code) { emitMove(*code, md); emitAdj(*code, ad); }
        p = x.first;
    }
    if (p != endCell) { int md = mvd(p, endCell); cost += abs(md); if (code) emitMove(*code, md); }
    return cost;
}
static int setCells(const State &s, vector<pair<int,int>> &want, int endCell, int &bestDir) {
    int c0 = setCellsDir(s, want, endCell, 0, nullptr), c1 = setCellsDir(s, want, endCell, 1, nullptr);
    bestDir = c1 < c0; return min(c0, c1);
}

static chrono::steady_clock::time_point T0;
double BUDGET = 1000;
static bool overTime() { return chrono::duration<double, milli>(chrono::steady_clock::now() - T0).count() > BUDGET; }
static string solve() {
    beams.assign(n + 1, {}); seen.assign(n + 1, {}); arena.clear();
    arena.push_back({-1, ""});
    State s0; s0.c.fill(0); s0.pos = 0; s0.cost = 0; s0.steps = 0; s0.node = 0;
    s0.h = hashOf(s0); beams[0].push_back(s0); seen[0][s0.h] = 0;
    int MAXM = 30;
    for (int i = 0; i < n; i++) {
        if (W > 3 && (i & 7) == 0 && overTime()) return "";
        auto &B = beams[i];
        if (B.empty()) continue;
        // keep the PRE*W cheapest, then rank them by cost plus a greedy estimate of the next HOR letters
        if ((int)B.size() > PRE * W) {
            nth_element(B.begin(), B.begin() + PRE * W, B.end(), [](const State &a, const State &b) { return a.cost < b.cost; });
            B.resize(PRE * W);
        }
        for (auto &st : B) {
            if (HOR <= 0) { st.key = st.cost; continue; }
            array<uint8_t, NC> c = st.c; int p = st.pos, est = 0;
            for (int j = i; j < min(n, i + HOR); j++) {
                int v = val(S[j]), bc = 1 << 30, bk = 0;
                for (int k = 0; k < NC; k++) { int x = abs(mvd(p, k)) + abs(adj(c[k], v)); if (x < bc) { bc = x; bk = k; } }
                est += bc + 1; p = bk; c[bk] = v;
            }
            st.key = st.cost * WC + est * WE;
        }
        sort(B.begin(), B.end(), [](const State &a, const State &b) { return a.key < b.key || (a.key == b.key && a.cost < b.cost); });
        if ((int)B.size() > W) B.resize(W);
        seen[i].clear();
        // repetitions starting at i: for each m, the number of full repeats
        vector<int> reps(MAXM + 1, 0);
        for (int m = 1; m <= MAXM && i + m <= n; m++) {
            int k = 1; while (i + (k + 1) * m <= n && S.compare(i, m, S, i + k * m, m) == 0) k++;
            reps[m] = k;
        }
        int ch = val(S[i]);
        int rank = 0;
        for (auto &st : B) {
            rank++;
            // 1) one letter
            for (int c = 0; c < NC; c++) {
                int md = mvd(st.pos, c), ad = adj(st.c[c], ch);
                int cost = abs(md) + abs(ad) + 1;
                State ns = st; ns.pos = c; ns.c[c] = ch; ns.cost += cost; ns.steps += cost;
                ns.h = st.h ^ ZP[st.pos] ^ ZP[c] ^ ZC[c][st.c[c]] ^ ZC[c][ch];
                if (ns.steps <= 4000) {
                    auto it = seen[i + 1].find(ns.h);
                    if (it == seen[i + 1].end() || beams[i + 1][it->second].cost > ns.cost) {
                        string f; emitMove(f, md); emitAdj(f, ad); f += '.';
                        pushH(i + 1, ns, f, st.node);
                    }
                }
                // clear with [-] or [+] first when the cell is far from the letter
                if (st.c[c] != 0 && abs(adj(0, ch)) + 3 < abs(ad)) {
                    State n2 = st; n2.pos = c; n2.c[c] = ch;
                    int a0 = adj(0, ch); string g; emitMove(g, md);
                    int v = st.c[c]; bool up = (NA - v) < v;
                    g += up ? "[+]" : "[-]"; emitAdj(g, a0); g += '.';
                    n2.cost += g.size(); n2.steps += abs(md) + 2 * (up ? NA - v : v) + 1 + abs(a0) + 1;
                    push(i + 1, n2, g, st.node);
                }
            }
            // 1b) a run v, v+d, ... ending before the space, each term with an optional fixed suffix: [. suffix d-step]
            if (rank <= LW) for (int d : {1, -1, 2, -2, 3, -3}) for (int q = 0; q <= 2; q++) for (int po : {0, q}) {
                if (q == 0 && po) continue; if (q && po == 0 && false) continue;
                int T = rampTerms(i, d, q, n, po); if (T < 3) continue;
                int rv = val(S[i + po]);
                // the other letters of a term, in order
                vector<int> qv; for (int u = 0; u <= q; u++) if (u != po) qv.push_back(val(S[i + u]));
                for (int dc = -CR; dc <= CR; dc++) for (int dir = -1; dir <= (q ? 1 : -1); dir += 2) {
                    int R = ((st.pos + dc) % NC + NC) % NC;
                    vector<int> qc(q); for (int u = 0; u < q; u++) qc[u] = ((R + dir * (u + 1)) % NC + NC) % NC;
                    vector<pair<int,int>> want;
                    for (int u = 0; u < q; u++) if (st.c[qc[u]] != qv[u]) want.push_back({qc[u], qv[u]});
                    want.push_back({R, rv});
                    int bd; int pre = setCells(st, want, R, bd);
                    // body visits the term in order starting at R, ends at R
                    int body = 0, p = R, qi = 0;
                    for (int u = 0; u <= q; u++) { int c = u == po ? R : qc[qi++]; body += abs(mvd(p, c)) + 1; p = c; }
                    body += abs(mvd(p, R)) + abs(d);
                    State ns = st; ns.pos = R; ns.c[R] = 0; for (int u = 0; u < q; u++) ns.c[qc[u]] = qv[u];
                    ns.cost += pre + body + 2; ns.steps += pre + T * (body + 1) + 1;
                    int tgt = i + T * (1 + q);
                    if (ns.steps > 4000) continue;
                    { uint64_t h = hashOf(ns); auto it = seen[tgt].find(h); if (it != seen[tgt].end() && beams[tgt][it->second].cost <= ns.cost) continue; }
                    string f; setCellsDir(st, want, R, bd, &f); f += '['; p = R; qi = 0;
                    for (int u = 0; u <= q; u++) { int c = u == po ? R : qc[qi++]; emitMove(f, mvd(p, c)); p = c; f += '.'; }
                    emitMove(f, mvd(p, R)); emitAdj(f, d); f += ']';
                    push(tgt, ns, f, st.node);
                }
            }
            // 2) loops over a repeated pattern
            if (rank <= LW) for (int m = 1; m <= MAXM; m++) {
                int kmax = reps[m]; if (kmax < 2 || kmax * m < 4) continue;
                bool sub = false; for (int q = 1; q < m && !sub; q++) if (m % q == 0) { bool ok = true; for (int j = q; j < m && ok; j++) ok = S[i + j] == S[i + j - q]; sub = ok; }
                if (sub && m > UNR) continue;
                // distinct letters of the pattern, in order of first use
                vector<int> letters; for (int j = 0; j < m; j++) { int v = val(S[i + j]); if (find(letters.begin(), letters.end(), v) == letters.end()) letters.push_back(v); }
                int L = letters.size();
                // body tokens: a letter (index in letters) or a run to Z/A from a scratch cell (-1 - j : start j, length rl)
                struct Tok { int l, v, d, len; };
                vector<Tok> toks; letters.clear(); bool hasRamp = false;
                for (int j = 0; j < m;) {
                    int rl = 0, d = 0;
                    for (int dd : {1, -1, 2, -2}) { if (rl) break; int r = rampLen(i + j, dd, i + m); if (r >= 4) { rl = r; d = dd; } }
                    if (rl) { toks.push_back({-1, val(S[i + j]), d, rl}); j += rl; hasRamp = true; continue; }
                    int v = val(S[i + j]); int l = find(letters.begin(), letters.end(), v) - letters.begin();
                    if (l == (int)letters.size()) letters.push_back(v);
                    toks.push_back({l, v, 0, 1}); j++;
                }
                if (m > 12 && !hasRamp) continue;
                L = letters.size(); if (L + 2 > NC) continue;
                vector<int> ks; if (kmax <= 26) ks = {kmax}; else ks = {26};
                for (int k : ks) {
                    for (int dC = -CR; dC <= CR; dC++) for (int dir = -1; dir <= 1; dir += 2) { int C = ((st.pos + dC) % NC + NC) % NC;
                        // letter cells: C+dir, C+2dir, ...
                        vector<int> cell(L + 1); for (int l = 0; l <= L; l++) cell[l] = ((C + dir * (l + 1)) % NC + NC) % NC;
                        int scr = cell[L];
                        // counter: value k with '-' decrement, or 27-k with '+'
                        for (int up = 0; up < 2; up++) {
                            int cv = up ? NA - k : k;
                            vector<pair<int,int>> want;
                            for (int l = 0; l < L; l++) if (st.c[cell[l]] != letters[l]) want.push_back({cell[l], letters[l]});
                            if (hasRamp && st.c[scr] != 0) want.push_back({scr, 0});
                            want.push_back({C, cv});
                            int bd; int preCost = setCells(st, want, C, bd);
                            int bodyCost = 1, bodySteps = 1, p = C;
                            for (auto &t : toks) {
                                if (t.l >= 0) { bodyCost += abs(mvd(p, cell[t.l])) + 1; bodySteps += abs(mvd(p, cell[t.l])) + 1; p = cell[t.l]; }
                                else { int a = abs(adj(0, t.v)); bodyCost += abs(mvd(p, scr)) + a + 3 + abs(t.d); bodySteps += abs(mvd(p, scr)) + a + 1 + (2 + abs(t.d)) * t.len; p = scr; }
                            }
                            bodyCost += abs(mvd(p, C)); bodySteps += abs(mvd(p, C));
                            State ns = st; ns.pos = C; ns.c[C] = 0;
                            for (int l = 0; l < L; l++) ns.c[cell[l]] = letters[l];
                            if (hasRamp) ns.c[scr] = 0;
                            ns.cost += preCost + bodyCost + 2; ns.steps += preCost + k * (bodySteps + 2) + 1;
                            int tgt = i + k * m;
                            if (ns.steps > 4000) continue;
                            { uint64_t h = hashOf(ns); auto it = seen[tgt].find(h); if (it != seen[tgt].end() && beams[tgt][it->second].cost <= ns.cost) continue; }
                            string f; setCellsDir(st, want, C, bd, &f); f += '[';
                            p = C;
                            for (auto &t : toks) {
                                if (t.l >= 0) { emitMove(f, mvd(p, cell[t.l])); p = cell[t.l]; f += '.'; }
                                else { emitMove(f, mvd(p, scr)); p = scr; emitAdj(f, adj(0, t.v)); f += "[."; emitAdj(f, t.d); f += ']'; }
                            }
                            emitMove(f, mvd(p, C)); f += up ? '+' : '-'; f += ']';
                            push(tgt, ns, f, st.node);
                        }
                    }
                }
            }
        }
        B.clear(); B.shrink_to_fit();
    }
    auto &F = beams[n];
    int b = 0; for (int j = 1; j < (int)F.size(); j++) if (F[j].cost < F[b].cost) b = j;
    vector<string> parts; for (int x = F[b].node; x > 0; x = arena[x].parent) parts.push_back(arena[x].frag);
    string out; for (int j = parts.size() - 1; j >= 0; j--) out += parts[j];
    return out;
}
int main() {
    T0 = chrono::steady_clock::now(); initZ();
    if (getenv("CR_B")) BUDGET = atof(getenv("CR_B"));
    if (getenv("CR_H")) HOR = atoi(getenv("CR_H"));
    if (getenv("CR_PRE")) PRE = atoi(getenv("CR_PRE"));
    if (getenv("CR_UNR")) UNR = atoi(getenv("CR_UNR"));
    if (getenv("CR_LWD")) LWD = atoi(getenv("CR_LWD"));
    if (getenv("CR_CR")) CR = atoi(getenv("CR_CR"));
    if (getenv("CR_WC")) WC = atoi(getenv("CR_WC"));
    if (getenv("CR_WE")) WE = atoi(getenv("CR_WE"));
    getline(cin, S);
    while (!S.empty() && (S.back() == '\r' || S.back() == '\n')) S.pop_back();
    n = S.size();
    string best;
    for (int w : {3, 8, 30, 80, 200, 500, 1200}) {
        W = w; LW = getenv("CR_NOLW") ? 0 : max(3, w / LWD);
        string o = solve(); if (getenv("CR_DBG")) fprintf(stderr, "W=%d len=%zu t=%.0f\n", w, o.size(), chrono::duration<double, milli>(chrono::steady_clock::now() - T0).count());
        if (o.empty() && !best.empty()) break;
        if (best.empty() || (!o.empty() && o.size() < best.size())) best = o;
        if (overTime()) break;
    }
    cout << best << endl;
}
