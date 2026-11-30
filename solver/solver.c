/*
 * Perfect Connect Four solver (7x6), used only as a *grader*.
 * Negamax + alpha-beta, null-window search, transposition table,
 * bitboards, and threat-based move ordering (after Pascal Pons' tutorial).
 *
 * Score convention: from the side to move's perspective.
 *   > 0  win  (larger = faster win)
 *   = 0  draw
 *   < 0  loss (more negative = faster loss)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define W 7
#define H 6
#define MIN_SCORE (-(W * H) / 2 + 3)
#define MAX_SCORE ((W * H + 1) / 2 - 3)

typedef uint64_t u64;

static u64 BOTTOM, BOARD;
static int ORDER[W];

typedef struct { u64 cur, mask; int moves; } Pos;

/* ---- transposition table ---- */
#define TT_SIZE ((1u << 23) + 9)
static u64 *tt_key;
static uint8_t *tt_val;
static unsigned long long node_count;
static unsigned long long node_limit = 0; /* 0 = unlimited */
static int aborted;

static void tt_reset(void) {
    memset(tt_key, 0, sizeof(u64) * TT_SIZE);
    memset(tt_val, 0, TT_SIZE);
}

static u64 col_mask(int c) { return ((1ULL << H) - 1) << (c * (H + 1)); }

static void init(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    BOTTOM = 0;
    for (int c = 0; c < W; c++) BOTTOM |= 1ULL << (c * (H + 1));
    BOARD = BOTTOM * ((1ULL << H) - 1);
    for (int i = 0; i < W; i++) ORDER[i] = W / 2 + (1 - 2 * (i % 2)) * (i + 1) / 2;
    tt_key = calloc(TT_SIZE, sizeof(u64));
    tt_val = calloc(TT_SIZE, 1);
}

static u64 winning_cells(u64 p, u64 mask) {
    u64 r = (p << 1) & (p << 2) & (p << 3); /* vertical */
    const int shifts[3] = {H + 1, H, H + 2};
    for (int k = 0; k < 3; k++) {
        int s = shifts[k];
        u64 q = (p << s) & (p << 2 * s);
        r |= q & (p << 3 * s);
        r |= q & (p >> s);
        q = (p >> s) & (p >> 2 * s);
        r |= q & (p << s);
        r |= q & (p >> 3 * s);
    }
    return r & (BOARD ^ mask);
}

static inline u64 possible(const Pos *P) { return (P->mask + BOTTOM) & BOARD; }
static inline int popcount(u64 m) { return __builtin_popcountll(m); }

static u64 nonlosing_moves(const Pos *P) {
    u64 pm = possible(P);
    u64 opp_win = winning_cells(P->cur ^ P->mask, P->mask);
    u64 forced = pm & opp_win;
    if (forced) {
        if (forced & (forced - 1)) return 0; /* two threats: lost */
        pm = forced;
    }
    return pm & ~(opp_win >> 1); /* never play directly below an opponent threat */
}

static inline void play(Pos *P, u64 move) {
    P->cur ^= P->mask;
    P->mask |= move;
    P->moves++;
}

static int negamax(const Pos *P, int alpha, int beta) {
    node_count++;
    if (node_limit && node_count > node_limit) { aborted = 1; return 0; }
    u64 next = nonlosing_moves(P);
    if (!next) return -(W * H - P->moves) / 2;
    if (P->moves >= W * H - 2) return 0;

    int lo = -(W * H - 2 - P->moves) / 2;
    if (alpha < lo) { alpha = lo; if (alpha >= beta) return alpha; }
    int hi = (W * H - 1 - P->moves) / 2;
    u64 key = P->cur + P->mask;
    unsigned idx = (unsigned)(key % TT_SIZE);
    if (tt_key[idx] == key && tt_val[idx]) hi = tt_val[idx] + MIN_SCORE - 1;
    if (beta > hi) { beta = hi; if (alpha >= beta) return beta; }

    /* order moves by number of threats they create (stable, center-first) */
    u64 mv[W]; int sc[W]; int n = 0;
    for (int i = W - 1; i >= 0; i--) {
        u64 m = next & col_mask(ORDER[i]);
        if (!m) continue;
        int s = popcount(winning_cells(P->cur | m, P->mask));
        int j = n++;
        while (j && sc[j - 1] > s) { mv[j] = mv[j - 1]; sc[j] = sc[j - 1]; j--; }
        mv[j] = m; sc[j] = s;
    }
    for (int i = n - 1; i >= 0; i--) {
        Pos Q = *P;
        play(&Q, mv[i]);
        int s = -negamax(&Q, -beta, -alpha);
        if (s >= beta) return s;
        if (s > alpha) alpha = s;
    }
    tt_key[idx] = key;
    tt_val[idx] = (uint8_t)(alpha - MIN_SCORE + 1);
    return alpha;
}

static int can_win_next(const Pos *P) {
    return (winning_cells(P->cur, P->mask) & possible(P)) != 0;
}

static int solve(const Pos *P) {
    if (can_win_next(P)) return (W * H + 1 - P->moves) / 2;
    int lo = -(W * H - P->moves) / 2, hi = (W * H + 1 - P->moves) / 2;
    while (lo < hi) {
        int med = lo + (hi - lo) / 2;
        if (med <= 0 && lo / 2 < med) med = lo / 2;
        else if (med >= 0 && hi / 2 > med) med = hi / 2;
        int r = negamax(P, med, med + 1);
        if (r <= med) hi = r; else lo = r;
    }
    return lo;
}

/* ---- public API (ctypes) ---- */

/* Score of the position for the side to move. */
int c4_solve(u64 cur, u64 mask, int moves) {
    init();
    Pos P = {cur, mask, moves};
    return solve(&P);
}

/* Fill out[7] with the score of playing each column (from the mover's view);
 * illegal columns get -1000. Returns nodes searched. */
unsigned long long c4_analyze(u64 cur, u64 mask, int moves, int *out) {
    init();
    node_count = 0;
    aborted = 0;
    Pos P = {cur, mask, moves};
    u64 win = winning_cells(cur, mask);
    for (int c = 0; c < W; c++) {
        u64 m = possible(&P) & col_mask(c);
        if (!m) { out[c] = -1000; continue; }
        if (win & m) { out[c] = (W * H + 1 - moves) / 2; continue; }
        Pos Q = P;
        play(&Q, m);
        out[c] = -solve(&Q);
        if (aborted) { tt_reset(); return ~0ULL; } /* partial results: discard */
    }
    return node_count;
}

void c4_reset(void) { init(); tt_reset(); }
void c4_set_node_limit(unsigned long long n) { node_limit = n; }
