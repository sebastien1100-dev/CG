// opt.cpp MAPIDX WIDTH [WANG] : offline beam search over the whole race for one map of maps.txt.
// Prints "title time" and the action sequence "rot,thr rot,thr ...".
#define NOMAIN
#include "bot.cpp"

struct Node { Car c; double ev; int parent; int8_t rot; uint8_t thr; };

int main(int argc, char **argv) {
    initTables();
    int idx = atoi(argv[1]); int W = atoi(argv[2]);
    W_ANG = argc > 3 ? atof(argv[3]) : 20;
    W_VEL = argc > 4 ? atof(argv[4]) : 0;
    ifstream in("maps.txt"); string line, title;
    for (int i = 0; i < idx && getline(in, line); i++) {}
    { stringstream ss(line); string ist; ss >> title >> ist; string rest; getline(ss, rest);
      vector<pair<int,int>> m; stringstream s2(rest); string tok; while (getline(s2, tok, ';')) { stringstream s3(tok); int x, y; s3 >> x >> y; m.push_back({x, y}); }
      NCP = m.size(); TOTAL = NCP * 3;
      for (int i = 0; i < TOTAL; i++) { cpx[i] = m[(i + 1) % NCP].first; cpy[i] = m[(i + 1) % NCP].second; }
      Car c; c.x = m[0].first; c.y = m[0].second; c.vx = c.vy = 0; c.cur = 0; c.fin = 0;
      c.ang = (int)lround(atan2(m[1].second - m[0].second, m[1].first - m[0].first) * 180 / PI); c.ang = ((c.ang % 360) + 360) % 360;
      best.rot[0] = 0;  // unused
      vector<vector<Node>> layers;
      layers.push_back({Node{c, 0, -1, 0, 0}});
      static const int ROTS[] = {-18, -15, -12, -9, -6, -3, 0, 3, 6, 9, 12, 15, 18};
      static const int THRS[] = {0, 50, 100, 150, 200};
      double bestFin = 1e9; int bestT = -1, bestI = -1;
      for (int t = 0; t < 600 && bestT < 0; t++) {
          vector<Node> nxt; nxt.reserve((size_t)layers.back().size() * 65);
          unordered_set<uint64_t> seen;
          const vector<Node> &L = layers.back();
          for (int i = 0; i < (int)L.size(); i++) {
              for (int r : ROTS) for (int th : THRS) {
                  Car d = L[i].c; step(d, r, th, t);
                  if (d.cur >= TOTAL) { if (d.fin < bestFin) { bestFin = d.fin; bestT = t; bestI = nxt.size(); } nxt.push_back(Node{d, 1e18, i, (int8_t)r, (uint8_t)th}); continue; }
                  uint64_t h = ((uint64_t)(int)d.x * 1000003ULL) ^ ((uint64_t)(int)d.y * 998244353ULL) ^ ((uint64_t)(int)(d.vx + 5000) << 20) ^ ((uint64_t)(int)(d.vy + 5000) << 34) ^ ((uint64_t)d.ang << 48) ^ ((uint64_t)d.cur << 57);
                  if (!seen.insert(h).second) continue;
                  nxt.push_back(Node{d, evalCar(d, t), i, (int8_t)r, (uint8_t)th});
              }
          }
          if (bestT >= 0) { layers.push_back(nxt); break; }
          if ((int)nxt.size() > W) {
              nth_element(nxt.begin(), nxt.begin() + W, nxt.end(), [](const Node &a, const Node &b) { return a.ev > b.ev; });
              nxt.resize(W);
          }
          layers.push_back(move(nxt));
      }
      // backtrack
      vector<pair<int,int>> acts;
      int li = layers.size() - 1, ni = bestI;
      while (li > 0) { const Node &n = layers[li][ni]; acts.push_back({n.rot, n.thr}); ni = n.parent; li--; }
      reverse(acts.begin(), acts.end());
      printf("%s %.4f %d\n", title.c_str(), bestFin, (int)acts.size());
      for (auto &a : acts) printf("%d,%d ", a.first, a.second);
      printf("\n");
    }
}
