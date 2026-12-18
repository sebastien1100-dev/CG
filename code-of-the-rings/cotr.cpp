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
struct State { array<uint8_t, NC> c; int pos, cost, steps, node; uint64_t h; };

static inline int mvd(int a, int b) { int d = ((b - a) % NC + NC) % NC; return d <= NC - d ? d : d - NC; }
static inline int adj(int a, int b) { int d = ((b - a) % NA + NA) % NA; return d <= NA - d ? d : d - NA; }
static inline void emitMove(string &s, int d) { if (d > 0) s.append(d, '>'); else s.append(-d, '<'); }
static inline void emitAdj(string &s, int d) { if (d > 0) s.append(d, '+'); else s.append(-d, '-'); }
static uint64_t hashOf(const State &s) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < NC; i++) { h ^= s.c[i]; h *= 1099511628211ull; }
    h ^= s.pos; h *= 1099511628211ull; return h;
}

vector<vector<State>> beams;
vector<unordered_map<uint64_t, int>> seen;

static void push(int i, State &st, const string &frag, int parentNode) {
    if (st.steps > 4000) return;
    st.h = hashOf(st);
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
double BUDGET = 150;
static bool overTime() { return chrono::duration<double, milli>(chrono::steady_clock::now() - T0).count() > BUDGET; }
static string solve() {
    beams.assign(n + 1, {}); seen.assign(n + 1, {}); arena.clear();
    arena.push_back({-1, ""});
    State s0; s0.c.fill(0); s0.pos = 0; s0.cost = 0; s0.steps = 0; s0.node = 0;
    s0.h = hashOf(s0); beams[0].push_back(s0); seen[0][s0.h] = 0;
    int MAXM = 12;
    for (int i = 0; i < n; i++) {
        if (W > 3 && (i & 7) == 0 && overTime()) return "";
        auto &B = beams[i];
        if (B.empty()) continue;
        sort(B.begin(), B.end(), [](const State &a, const State &b) { return a.cost < b.cost; });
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
                string f; emitMove(f, md); emitAdj(f, ad); f += '.';
                push(i + 1, ns, f, st.node);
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
            // 2) loops over a repeated pattern
            if (rank <= LW) for (int m = 1; m <= MAXM; m++) {
                int kmax = reps[m]; if (kmax < 2 || kmax * m < 4) continue;
                bool sub = false; for (int q = 1; q < m && !sub; q++) if (m % q == 0) { bool ok = true; for (int j = q; j < m && ok; j++) ok = S[i + j] == S[i + j - q]; sub = ok; }
                if (sub) continue;
                // distinct letters of the pattern, in order of first use
                vector<int> letters; for (int j = 0; j < m; j++) { int v = val(S[i + j]); if (find(letters.begin(), letters.end(), v) == letters.end()) letters.push_back(v); }
                int L = letters.size(); if (L + 1 > NC) continue;
                vector<int> lidx(m); for (int j = 0; j < m; j++) lidx[j] = find(letters.begin(), letters.end(), val(S[i + j])) - letters.begin();
                vector<int> ks; if (kmax <= 26) ks = {kmax}; else ks = {26};
                for (int k : ks) {
                    for (int dC = -CR; dC <= CR; dC++) for (int dir = -1; dir <= 1; dir += 2) { int C = ((st.pos + dC) % NC + NC) % NC;
                        // letter cells: C+dir, C+2dir, ...
                        vector<int> cell(L); for (int l = 0; l < L; l++) cell[l] = ((C + dir * (l + 1)) % NC + NC) % NC;
                        // counter: value k with '-' decrement, or 27-k with '+'
                        for (int up = 0; up < 2; up++) {
                            int cv = up ? NA - k : k;
                            vector<pair<int,int>> want;
                            for (int l = 0; l < L; l++) if (st.c[cell[l]] != letters[l]) want.push_back({cell[l], letters[l]});
                            want.push_back({C, cv});
                            int bd; int preCost = setCells(st, want, C, bd);
                            int bodyCost = m + 1, p = C;
                            for (int j = 0; j < m; j++) { int l = lidx[j]; bodyCost += abs(mvd(p, cell[l])); p = cell[l]; }
                            bodyCost += abs(mvd(p, C));
                            State ns = st; ns.pos = C; ns.c[C] = 0;
                            for (int l = 0; l < L; l++) ns.c[cell[l]] = letters[l];
                            ns.cost += preCost + bodyCost + 2; ns.steps += preCost + k * (bodyCost + 2) + 1;
                            int tgt = i + k * m;
                            if (ns.steps > 4000) continue;
                            { uint64_t h = hashOf(ns); auto it = seen[tgt].find(h); if (it != seen[tgt].end() && beams[tgt][it->second].cost <= ns.cost) continue; }
                            string f; setCellsDir(st, want, C, bd, &f); f += '[';
                            p = C;
                            for (int j = 0; j < m; j++) { int l = lidx[j]; emitMove(f, mvd(p, cell[l])); p = cell[l]; f += '.'; }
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
    T0 = chrono::steady_clock::now();
    if (getenv("CR_B")) BUDGET = atof(getenv("CR_B"));
    getline(cin, S);
    while (!S.empty() && (S.back() == '\r' || S.back() == '\n')) S.pop_back();
    n = S.size();
    string best;
    for (int w : {3, 8, 30, 80, 200, 500, 1200}) {
        W = w; LW = max(3, w / 6);
        string o = solve();
        if (o.empty() && !best.empty()) break;
        if (best.empty() || (!o.empty() && o.size() < best.size())) best = o;
        if (overTime()) break;
    }
    cout << best << endl;
}
