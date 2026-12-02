/* Toroidal 4x4 tic-tac-toe vs an optimal (minimax) opponent.
 *
 * Board is (Z/4Z)^2: rows and columns wrap. A winning line is any 4 cells
 * {p + k*v : k=0..3} where the step v has order 4. The 6 direction classes
 * (rows, cols, both diagonals, slope 2, slope 1/2) give 24 lines. First
 * player has a forced win.
 *
 * TUI: arrow keys (or hjkl) move the cursor on the grid -- with wraparound,
 * fitting the torus -- Enter/Space places your mark, q quits.
 *
 * Build:  cc -O2 -o ttt4 ttt4.c
 * Run:    ./ttt4
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <termios.h>
#include <signal.h>

/* ---------- game geometry ---------- */

static int idx(int x, int y) { return (x & 3) + 4 * (y & 3); }

static uint16_t LM[24];          /* bitmask of each of the 24 winning lines */
static int LINE_CELLS[24][4];    /* the 4 cells of each line (for highlighting) */
static int NLINES = 0;

static void build_lines(void) {
    static const int DIRS[6][2] = {{1,0},{0,1},{1,1},{1,3},{1,2},{2,1}};
    /* dedupe: a line is a set of 4 cells; key by sorted bitmask */
    uint16_t seen[64];
    int nseen = 0;
    for (int d = 0; d < 6; d++) {
        int a = DIRS[d][0], b = DIRS[d][1];
        for (int px = 0; px < 4; px++)
            for (int py = 0; py < 4; py++) {
                int cells[4];
                uint16_t m = 0;
                for (int k = 0; k < 4; k++) {
                    cells[k] = idx(px + k*a, py + k*b);
                    m |= (uint16_t)(1u << cells[k]);
                }
                if (__builtin_popcount(m) != 4) continue;   /* step not order 4 */
                int dup = 0;
                for (int i = 0; i < nseen; i++) if (seen[i] == m) { dup = 1; break; }
                if (dup) continue;
                seen[nseen++] = m;
                LM[NLINES] = m;
                for (int k = 0; k < 4; k++) LINE_CELLS[NLINES][k] = cells[k];
                NLINES++;
            }
    }
}

static int wins(uint16_t mask) {
    for (int i = 0; i < NLINES; i++) if ((mask & LM[i]) == LM[i]) return 1;
    return 0;
}

/* index of the winning line in `mask`, or -1 */
static int won_line(uint16_t mask) {
    for (int i = 0; i < NLINES; i++) if ((mask & LM[i]) == LM[i]) return i;
    return -1;
}

/* ---------- minimax with a hash-table transposition cache ----------
 *
 * State is fully described by (xm, om): whose turn it is follows from the
 * stone counts (X moves first, so it is X's turn iff #X == #O). We pack the
 * result of each solved position as one byte: bits 0..1 = value+1 (0,1,2 for
 * loss/draw/win for the side to move), bits 2..6 = distance-to-result in plies.
 */

#define TBITS 24
#define TSIZE (1u << TBITS)          /* ~16.7M slots; ~7.7M positions => load ~0.46 */
#define TMASK (TSIZE - 1)
#define EMPTY_KEY 0xFFFFFFFFu        /* xm,om are disjoint, so this key never occurs */

static uint32_t *tab_key;
static uint8_t  *tab_val;

static void tab_init(void) {
    tab_key = malloc((size_t)TSIZE * sizeof(uint32_t));
    tab_val = malloc((size_t)TSIZE * sizeof(uint8_t));
    if (!tab_key || !tab_val) { fprintf(stderr, "out of memory\n"); exit(1); }
    memset(tab_key, 0xFF, (size_t)TSIZE * sizeof(uint32_t));  /* all EMPTY_KEY */
}

static uint32_t hash32(uint32_t k) {   /* a cheap integer finalizer */
    k ^= k >> 16; k *= 0x45d9f3bu;
    k ^= k >> 16; k *= 0x45d9f3bu;
    k ^= k >> 16;
    return k;
}

static int tab_get(uint32_t key, uint8_t *out) {
    uint32_t h = hash32(key) & TMASK;
    for (;;) {
        uint32_t k = tab_key[h];
        if (k == key) { *out = tab_val[h]; return 1; }
        if (k == EMPTY_KEY) return 0;
        h = (h + 1) & TMASK;
    }
}

static void tab_put(uint32_t key, uint8_t v) {
    uint32_t h = hash32(key) & TMASK;
    for (;;) {
        if (tab_key[h] == EMPTY_KEY) { tab_key[h] = key; tab_val[h] = v; return; }
        if (tab_key[h] == key) { tab_val[h] = v; return; }
        h = (h + 1) & TMASK;
    }
}

typedef struct { int val; int dist; } Res;   /* val in {-1,0,1}; dist in plies */

static Res solve(uint16_t xm, uint16_t om) {
    uint16_t occ = (uint16_t)(xm | om);
    if (occ == 0xFFFF) { Res r = {0, 0}; return r; }

    uint32_t key = ((uint32_t)xm << 16) | om;
    uint8_t packed;
    if (tab_get(key, &packed)) {
        Res r = { (int)(packed & 3) - 1, packed >> 2 };
        return r;
    }

    int turn = (__builtin_popcount(xm) == __builtin_popcount(om)) ? 0 : 1; /* 0=X */
    uint16_t my = turn == 0 ? xm : om;

    Res best = { -2, 0 };
    for (int c = 0; c < 16; c++) {
        uint16_t bit = (uint16_t)(1u << c);
        if (occ & bit) continue;
        uint16_t nm = (uint16_t)(my | bit);
        Res cand;
        if (wins(nm)) {
            cand.val = 1; cand.dist = 1;
        } else {
            Res sub = (turn == 0) ? solve(nm, om) : solve(xm, nm);
            cand.val = -sub.val; cand.dist = sub.dist + 1;
        }
        if (best.val == -2) { best = cand; continue; }
        if (cand.val > best.val) best = cand;
        else if (cand.val == best.val) {
            /* win => prefer shorter; loss => prefer longer; draw => shorter */
            int take = (cand.val == -1) ? (cand.dist > best.dist)
                                        : (cand.dist < best.dist);
            if (take) best = cand;
        }
    }
    uint8_t pv = (uint8_t)((best.val + 1) | (best.dist << 2));
    tab_put(key, pv);
    return best;
}

/* optimal move for the side to move; returns cell index, fills *out */
static int best_move(uint16_t xm, uint16_t om, Res *out) {
    uint16_t occ = (uint16_t)(xm | om);
    int turn = (__builtin_popcount(xm) == __builtin_popcount(om)) ? 0 : 1;
    uint16_t my = turn == 0 ? xm : om;
    Res best = { -2, 0 };
    int bm = -1;
    for (int c = 0; c < 16; c++) {
        uint16_t bit = (uint16_t)(1u << c);
        if (occ & bit) continue;
        uint16_t nm = (uint16_t)(my | bit);
        Res cand;
        if (wins(nm)) { cand.val = 1; cand.dist = 1; }
        else { Res s = (turn==0)?solve(nm,om):solve(xm,nm); cand.val=-s.val; cand.dist=s.dist+1; }
        int take;
        if (best.val == -2) take = 1;
        else if (cand.val > best.val) take = 1;
        else if (cand.val == best.val)
            take = (cand.val == -1) ? (cand.dist > best.dist) : (cand.dist < best.dist);
        else take = 0;
        if (take) { best = cand; bm = c; }
    }
    *out = best;
    return bm;
}

/* ---------- terminal raw mode ---------- */

static struct termios orig_termios;
static int raw_active = 0;

static void disable_raw(void) {
    if (raw_active) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
        printf("\033[?25h");        /* show cursor */
        fflush(stdout);
        raw_active = 0;
    }
}

static void on_signal(int sig) { (void)sig; disable_raw(); _exit(1); }

static void enable_raw(void) {
    tcgetattr(STDIN_FILENO, &orig_termios);
    atexit(disable_raw);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    struct termios raw = orig_termios;
    raw.c_lflag &= ~(ICANON | ECHO);   /* unbuffered, no echo */
    raw.c_cc[VMIN] = 1;                 /* read() returns after >=1 byte */
    raw.c_cc[VTIME] = 0;
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
    printf("\033[?25l");               /* hide cursor */
    raw_active = 1;
}

/* one logical key; arrows are returned as the letters U/D/R/L */
enum { K_UP='U', K_DOWN='D', K_RIGHT='R', K_LEFT='L', K_ENTER='\n', K_QUIT='q' };

static int read_key(void) {
    unsigned char c;
    if (read(STDIN_FILENO, &c, 1) != 1) return -1;
    if (c == '\r') return '\n';
    if (c == ' ')  return '\n';
    if (c == 27) {                     /* ESC: maybe an arrow sequence */
        unsigned char seq[2];
        if (read(STDIN_FILENO, &seq[0], 1) != 1) return 27;
        if (read(STDIN_FILENO, &seq[1], 1) != 1) return 27;
        if (seq[0] == '[') switch (seq[1]) {
            case 'A': return K_UP;
            case 'B': return K_DOWN;
            case 'C': return K_RIGHT;
            case 'D': return K_LEFT;
        }
        return 27;
    }
    return c;
}

/* ---------- rendering ---------- */

static void render(uint16_t xm, uint16_t om, int cx, int cy,
                   int hsym_is_x, int win_line, const char *status) {
    printf("\033[2J\033[H");           /* clear + home */
    printf("  Toroidal 4x4 tic-tac-toe   (you are %s)\r\n", hsym_is_x ? "X" : "O");
    printf("  arrows/hjkl move (wraps), Enter places, q quits\r\n\r\n");
    printf("      x=0   1   2   3\r\n");
    printf("    +---+---+---+---+\r\n");
    for (int y = 0; y < 4; y++) {
        printf("y=%d |", y);
        for (int x = 0; x < 4; x++) {
            int c = idx(x, y);
            uint16_t bit = (uint16_t)(1u << c);
            const char *col = "";
            char ch = '.';
            if (xm & bit) { ch = 'X'; col = "\033[36m"; }     /* cyan */
            else if (om & bit) { ch = 'O'; col = "\033[31m"; } /* red */

            int on_cursor = (x == cx && y == cy);
            int on_win = 0;
            if (win_line >= 0)
                for (int k = 0; k < 4; k++)
                    if (LINE_CELLS[win_line][k] == c) on_win = 1;

            if (on_win)        printf(" \033[1;33m%c\033[0m ", ch);   /* bold yellow */
            else if (on_cursor) printf("\033[7m %s%c\033[0m\033[7m \033[0m", col, ch);
            else                printf(" %s%c\033[0m ", col, ch);
            printf("|");
        }
        printf("\r\n    +---+---+---+---+\r\n");
    }
    printf("\r\n  %s\r\n", status ? status : "");
    fflush(stdout);
}

/* ---------- main loop ---------- */

int main(void) {
    build_lines();
    tab_init();

    /* Ask side selection in normal (cooked) mode for simplicity. */
    printf("Toroidal 4x4 tic-tac-toe (first player has a forced win).\n");
    printf("Do you want to go first? [Y/n] ");
    fflush(stdout);
    int ch = getchar();
    int human_is_x = !(ch == 'n' || ch == 'N');
    /* drain rest of line */
    while (ch != '\n' && ch != EOF) ch = getchar();

    printf("Solving game tree (one-time)...\n");
    fflush(stdout);
    solve(0, 0);                       /* warm the cache; all later moves instant */

    enable_raw();

    uint16_t xm = 0, om = 0;
    int cx = 0, cy = 0;                 /* cursor */
    char status[160] = "";

    /* turn: 0 = X to move, 1 = O to move; X always goes first */
    for (;;) {
        int wl_x = won_line(xm), wl_o = won_line(om);
        if (wl_x >= 0 || wl_o >= 0) {
            int wl = wl_x >= 0 ? wl_x : wl_o;
            int x_won = wl_x >= 0;
            int human_won = (x_won == human_is_x);
            snprintf(status, sizeof status, "%s wins!  %s  (press q)",
                     x_won ? "X" : "O", human_won ? "You win." : "Computer wins.");
            render(xm, om, -1, -1, human_is_x, wl, status);
            while (read_key() != K_QUIT) {}
            break;
        }
        if ((uint16_t)(xm | om) == 0xFFFF) {
            render(xm, om, -1, -1, human_is_x, -1, "Draw. (press q)");
            while (read_key() != K_QUIT) {}
            break;
        }

        int turn = (__builtin_popcount(xm) == __builtin_popcount(om)) ? 0 : 1;
        int human_turn = (turn == 0) == human_is_x;

        if (human_turn) {
            Res v = solve(xm, om);
            snprintf(status, sizeof status,
                     "your move  [position value: %+d]", v.val);
            render(xm, om, cx, cy, human_is_x, -1, status);
            int k = read_key();
            if (k == K_QUIT || k == -1) break;   /* q or EOF */
            if (k == K_UP    || k == 'k') cy = (cy + 3) & 3;
            else if (k == K_DOWN  || k == 'j') cy = (cy + 1) & 3;
            else if (k == K_LEFT  || k == 'h') cx = (cx + 3) & 3;
            else if (k == K_RIGHT || k == 'l') cx = (cx + 1) & 3;
            else if (k == K_ENTER) {
                int c = idx(cx, cy);
                uint16_t bit = (uint16_t)(1u << c);
                if (!((xm | om) & bit)) {
                    if (turn == 0) xm |= bit; else om |= bit;
                }
            }
        } else {
            render(xm, om, -1, -1, human_is_x, -1, "Computer thinking...");
            Res v;
            int c = best_move(xm, om, &v);
            uint16_t bit = (uint16_t)(1u << c);
            if (turn == 0) xm |= bit; else om |= bit;
            /* brief pause so the move is visible */
            fflush(stdout);
        }
    }

    disable_raw();
    printf("\nBye.\n");
    free(tab_key);
    free(tab_val);
    return 0;
}
