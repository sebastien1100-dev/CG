// Prints the network value (side to move) for the first records of a raw position file.
#define main bot_main
#include "../uttt.cpp"
#undef main
int main(int argc, char **argv) {
    for (int m = 0; m < 512; m++) { WINM[m] = false; for (auto &l : LN) if ((m >> l[0] & 1) && (m >> l[1] & 1) && (m >> l[2] & 1)) WINM[m] = true; }
    for (int m = 0; m < 512; m++) { WC[m] = 0; for (int c = 0; c < 9; c++) if (!((m >> c) & 1) && WINM[m | (1 << c)]) WC[m] |= 1 << c; }
    initEval(); loadLearned(); loadNN();
    struct Rec { uint16_t b[18]; int8_t next, turn, pad[2]; float y, q; } r;
    FILE *f = fopen(argv[1], "rb");
    for (int i = 0; i < 5 && fread(&r, sizeof r, 1, f) == 1; i++) {
        St s; s.init(); memcpy(s.b, r.b, 36); s.turn = r.turn; s.next = r.next;
        s.mw[0] = s.mw[1] = s.closed = 0;
        for (int g = 0; g < 9; g++) {
            if (WINM[s.b[0][g]]) { s.mw[0] |= 1 << g; s.closed |= 1 << g; }
            else if (WINM[s.b[1][g]]) { s.mw[1] |= 1 << g; s.closed |= 1 << g; }
            else if ((s.b[0][g] | s.b[1][g]) == 511) s.closed |= 1 << g;
        }
        printf("%.4f ", nnValue(s));
    }
    printf("\n");
}
