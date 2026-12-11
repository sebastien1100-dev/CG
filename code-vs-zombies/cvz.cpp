// Code vs Zombies: exact simulation + Monte-Carlo search over move sequences, best plan kept across turns.
#pragma GCC optimize("O3,inline")
#include <bits/stdc++.h>
using namespace std;
using namespace std::chrono;

struct P { int x, y; };
struct St {
    P ash;
    vector<P> hum; vector<int> hid;
    vector<P> zom; vector<int> zid;
};

static uint32_t rs = 88172645u;
static inline uint32_t rng() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static long long FIB[200];

static inline void stepTo(P &a, P t, int sp) {
    double dx = t.x - a.x, dy = t.y - a.y, d = sqrt(dx * dx + dy * dy);
    if (d <= sp) { a = t; return; }
    a.x = (int)floor(a.x + dx / d * sp);
    a.y = (int)floor(a.y + dy / d * sp);
}

// one turn; returns points scored, -1 if all humans dead
static long long turn(St &s, P target) {
    // 1. zombies move toward nearest human (including Ash)
    for (auto &z : s.zom) {
        long long best = LLONG_MAX; P t = s.ash;
        long long dA = 1LL * (z.x - s.ash.x) * (z.x - s.ash.x) + 1LL * (z.y - s.ash.y) * (z.y - s.ash.y);
        best = dA;
        for (auto &h : s.hum) {
            long long d = 1LL * (z.x - h.x) * (z.x - h.x) + 1LL * (z.y - h.y) * (z.y - h.y);
            if (d < best) { best = d; t = h; }
        }
        stepTo(z, t, 400);
    }
    // 2. Ash moves
    stepTo(s.ash, target, 1000);
    // 3. kills
    long long hv = 1LL * s.hum.size() * s.hum.size() * 10, pts = 0;
    int n = 0;
    for (size_t i = 0; i < s.zom.size();) {
        long long d = 1LL * (s.zom[i].x - s.ash.x) * (s.zom[i].x - s.ash.x) + 1LL * (s.zom[i].y - s.ash.y) * (s.zom[i].y - s.ash.y);
        if (d <= 2000LL * 2000) {
            pts += hv * FIB[n + 2]; n++;
            s.zom[i] = s.zom.back(); s.zom.pop_back(); s.zid[i] = s.zid.back(); s.zid.pop_back();
        } else i++;
    }
    // 4. zombies eat humans
    for (size_t i = 0; i < s.hum.size();) {
        bool eaten = false;
        for (auto &z : s.zom) if (z.x == s.hum[i].x && z.y == s.hum[i].y) { eaten = true; break; }
        if (eaten) { s.hum[i] = s.hum.back(); s.hum.pop_back(); s.hid[i] = s.hid.back(); s.hid.pop_back(); }
        else i++;
    }
    if (s.hum.empty()) return -1;
    return pts;
}

// a plan: list of targets, then "chase nearest zombie" until the end
struct Plan { vector<P> tg; long long score; };

static P nearestZombie(const St &s) {
    long long best = LLONG_MAX; P t = s.ash;
    for (auto &z : s.zom) {
        long long d = 1LL * (z.x - s.ash.x) * (z.x - s.ash.x) + 1LL * (z.y - s.ash.y) * (z.y - s.ash.y);
        if (d < best) { best = d; t = z; }
    }
    return t;
}

static long long play(St s, const vector<P> &tg) {
    long long total = 0;
    for (int t = 0; t < 300 && !s.zom.empty(); t++) {
        P target = t < (int)tg.size() ? tg[t] : nearestZombie(s);
        long long r = turn(s, target);
        if (r < 0) return -1;
        total += r;
    }
    return s.zom.empty() ? total : total / 2;
}

static vector<P> randomPlan(const St &s) {
    vector<P> tg;
    int k = rng() % 6;
    for (int i = 0; i < k; i++) {
        P p;
        int mode = rng() % 3;
        if (mode == 0 || s.zom.empty()) p = {(int)(rng() % 16000), (int)(rng() % 9000)};
        else if (mode == 1) p = s.zom[rng() % s.zom.size()];
        else p = s.hum[rng() % s.hum.size()];
        int rep = 1 + rng() % 4;
        for (int j = 0; j < rep; j++) tg.push_back(p);
    }
    return tg;
}

int main() {
    FIB[0] = 0; FIB[1] = 1;
    for (int i = 2; i < 200; i++) FIB[i] = min(FIB[i - 1] + FIB[i - 2], (long long)4e17);
    Plan best; best.score = -2;
    int turnNo = 0;
    while (true) {
        St s;
        if (!(cin >> s.ash.x >> s.ash.y)) return 0;
        auto start = steady_clock::now();
        int hc; cin >> hc;
        for (int i = 0; i < hc; i++) { int id, x, y; cin >> id >> x >> y; s.hum.push_back({x, y}); s.hid.push_back(id); }
        int zc; cin >> zc;
        for (int i = 0; i < zc; i++) { int id, x, y, nx, ny; cin >> id >> x >> y >> nx >> ny; s.zom.push_back({x, y}); s.zid.push_back(id); }
        double limit = turnNo == 0 ? 900 : 85;
        // re-evaluate the kept plan (shifted by one turn)
        if (!best.tg.empty()) best.tg.erase(best.tg.begin());
        best.score = play(s, best.tg);
        int sims = 0;
        while (duration<double, milli>(steady_clock::now() - start).count() < limit) {
            vector<P> tg;
            if (best.score >= 0 && (rng() & 3) == 0 && !best.tg.empty()) {
                tg = best.tg;
                int i = rng() % tg.size();
                tg[i].x = max(0, min(15999, tg[i].x + (int)(rng() % 2001) - 1000));
                tg[i].y = max(0, min(8999, tg[i].y + (int)(rng() % 2001) - 1000));
            } else tg = randomPlan(s);
            long long sc = play(s, tg);
            sims++;
            if (sc > best.score) { best.score = sc; best.tg = tg; }
        }
        P out = best.tg.empty() ? nearestZombie(s) : best.tg[0];
        if (best.score < 0) {
            // no safe plan found: protect the human closest to danger
            out = s.hum[0];
        }
        cout << out.x << " " << out.y << " " << best.score << endl;
        cerr << "sims=" << sims << " best=" << best.score << endl;
        turnNo++;
    }
}
