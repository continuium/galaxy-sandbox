/* universe.c -- two galaxy initial conditions, standard methods, no scripted events.
 * Gravity: particle-mesh FFT (Hockney & Eastwood). Gas: SPH with Monaghan viscosity (as in GADGET).
 * Galaxies: live disks in Hernquist halos; kick-drift leapfrog; cores obey Newton's third law.
 * Star formation: Schmidt law. Supernovae return the same particle to the gas, so mass is conserved.
 * Simplifications: 2-D sheet, fixed SPH radius, fitted dynamical friction, time-compressed stars.
 * Dev: MMIO/ISR rules not applicable (WASM). float + libm used for simulation. */
#include <emscripten.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define SCR_W 1280U
#define SCR_H 720U
#define PIXELS (SCR_W * SCR_H)
#define TWO_PI 6.2831853f
#define PAD_N 512U                      /* FFT size; galaxy mesh uses one quadrant (isolated boundary) */
#define PAD_LOG 9U
#define MESH_N 256U
#define BOX 32.0f                       /* galaxy mesh width, world units */
#define CELL (BOX / (float)MESH_N)
#define DT 0.02f
#define P_MAX 262144U
#define STARS_PER 50000U
#define GAS_PER 6000U
#define GAS_MAX (2U * GAS_PER)
#define SPH_H 0.16f
#define HASH_N 200U                     /* HASH_N * SPH_H = BOX */
#define PAIR_MAX 0.25f                  /* largest acceleration one SPH pair may give */
#define NB_MAX 256U                     /* bounded neighbour search */
#define CORE_MAX 8U
#define SN_DELAY 1.6f
#define SF_RHO 0.006f             /* about the densest quarter of the gas */
#define BH_REACH 0.035f

typedef enum { KIND_STAR = 0, KIND_GAS = 1, KIND_DEAD = 2 } kind_e;
typedef enum { SCENE_MERGER = 0, SCENE_DISK = 1, SCENE_COUNT = 2 } scene_e;
typedef struct { float x, y, u, v, m, age, heat; uint8_t kind, massive, gen; } part_t;
typedef struct { float x, y, u, v, ax, ay, halo, a, bh; bool alive; } core_t;

static part_t s_p[P_MAX];
static core_t s_core[CORE_MAX];
static uint32_t s_n, s_ncore, s_rng = 1U, s_step, s_reborn, s_supernovae;
static scene_e s_scene;
static float s_re[PAD_N * PAD_N], s_im[PAD_N * PAD_N], s_green[PAD_N * PAD_N];
static float s_twr[PAD_N / 2U], s_twi[PAD_N / 2U], s_pot[MESH_N * MESH_N];
static float s_mtot, s_comx, s_comy;
static uint32_t s_start[HASH_N * HASH_N + 1U], s_fill[HASH_N * HASH_N], s_gid[P_MAX], s_order[P_MAX];
static float s_rho[P_MAX], s_gax[P_MAX], s_gay[P_MAX];
static uint32_t s_ngas;
static float s_acc[3][PIXELS], s_cam_x, s_cam_y, s_zoom = 1.0f;
static uint32_t s_pix[PIXELS];

static float frand(void)
{
    s_rng ^= s_rng << 13U; s_rng ^= s_rng >> 17U; s_rng ^= s_rng << 5U;
    return (float)(s_rng >> 8U) / 16777216.0f;
}

static float minf(float a, float b) { return (a < b) ? a : b; }

/* ---- FFT: forward leaves bit-reversed order, inverse consumes it; batched over columns ---- */
static void butterfly(uint32_t a, uint32_t b, float wr, float wi, uint32_t count, bool inv)
{
    float *const ar = &s_re[a], *const ai = &s_im[a], *const br = &s_re[b], *const bi = &s_im[b];
    for (uint32_t c = 0U; c < count; c++) {
        if (inv) {
            const float tr = br[c] * wr - bi[c] * wi, ti = br[c] * wi + bi[c] * wr;
            br[c] = ar[c] - tr; bi[c] = ai[c] - ti; ar[c] += tr; ai[c] += ti;
        } else {
            const float dr = ar[c] - br[c], di = ai[c] - bi[c];
            ar[c] += br[c]; ai[c] += bi[c];
            br[c] = dr * wr - di * wi; bi[c] = dr * wi + di * wr;
        }
    }
}

static void fft(uint32_t base, uint32_t stride, uint32_t count, uint32_t logn, bool inv)
{
    const uint32_t n = 1U << logn;
    for (uint32_t s = 0U; s < logn; s++) {
        const uint32_t half = inv ? (1U << s) : ((n / 2U) >> s);
        const uint32_t tw = (PAD_N / 2U) / half;
        for (uint32_t b = 0U; b < n; b += 2U * half) {
            for (uint32_t k = 0U; k < half; k++) {
                const float wi = inv ? -s_twi[k * tw] : s_twi[k * tw];
                butterfly(base + (b + k) * stride, base + (b + k + half) * stride, s_twr[k * tw], wi, count, inv);
            }
        }
    }
}

/* ---- galaxy gravity: convolve mass with -1/r (softened), zero-padded so nothing wraps round ---- */
static void green_init(void)
{
    for (uint32_t i = 0U; i < PAD_N / 2U; i++) {
        s_twr[i] = cosf(TWO_PI * (float)i / (float)PAD_N);
        s_twi[i] = -sinf(TWO_PI * (float)i / (float)PAD_N);
    }
    memset(s_im, 0, sizeof s_im);
    for (uint32_t y = 0U; y < PAD_N; y++) {
        for (uint32_t x = 0U; x < PAD_N; x++) {
            const float dx = CELL * (float)((x < MESH_N) ? x : (PAD_N - x));
            const float dy = CELL * (float)((y < MESH_N) ? y : (PAD_N - y));
            s_re[y * PAD_N + x] = -1.0f / sqrtf(dx * dx + dy * dy + CELL * CELL);
        }
    }
    for (uint32_t y = 0U; y < PAD_N; y++) { fft(y * PAD_N, 1U, 1U, PAD_LOG, false); }
    fft(0U, PAD_N, PAD_N, PAD_LOG, false);
    for (uint32_t i = 0U; i < PAD_N * PAD_N; i++) { s_green[i] = s_re[i] / (float)(PAD_N * PAD_N); }
}

/* Mesh coordinate of a world point; false outside the mesh. */
static bool mesh_at(float x, float y, uint32_t *idx, float *fx, float *fy)
{
    const float u = (x + 0.5f * BOX) / CELL, v = (y + 0.5f * BOX) / CELL;
    if (!((u >= 1.0f) && (v >= 1.0f) && (u < (float)(MESH_N - 3U)) && (v < (float)(MESH_N - 3U)))) { return false; }
    const uint32_t i = (uint32_t)u, j = (uint32_t)v;
    *idx = j * MESH_N + i; *fx = u - (float)i; *fy = v - (float)j;
    return true;
}

static void mesh_solve(void)
{
    uint32_t idx; float fx, fy;
    memset(s_re, 0, sizeof s_re); memset(s_im, 0, sizeof s_im);
    s_mtot = 0.0f; s_comx = 0.0f; s_comy = 0.0f;
    for (uint32_t i = 0U; i < s_n; i++) {
        const part_t *p = &s_p[i];
        if ((p->kind == (uint8_t)KIND_DEAD) || !mesh_at(p->x, p->y, &idx, &fx, &fy)) { continue; }
        const uint32_t o = (idx / MESH_N) * PAD_N + (idx % MESH_N);
        s_re[o] += p->m * (1.0f - fx) * (1.0f - fy); s_re[o + 1U] += p->m * fx * (1.0f - fy);
        s_re[o + PAD_N] += p->m * (1.0f - fx) * fy; s_re[o + PAD_N + 1U] += p->m * fx * fy;
        s_mtot += p->m; s_comx += p->m * p->x; s_comy += p->m * p->y;
    }
    if (s_mtot > 0.0f) { s_comx /= s_mtot; s_comy /= s_mtot; }
    for (uint32_t y = 0U; y < MESH_N; y++) { fft(y * PAD_N, 1U, 1U, PAD_LOG, false); }
    fft(0U, PAD_N, PAD_N, PAD_LOG, false);
    for (uint32_t i = 0U; i < PAD_N * PAD_N; i++) { s_re[i] *= s_green[i]; s_im[i] *= s_green[i]; }
    fft(0U, PAD_N, PAD_N, PAD_LOG, true);
    for (uint32_t y = 0U; y < MESH_N; y++) {
        fft(y * PAD_N, 1U, 1U, PAD_LOG, true);
        memcpy(&s_pot[y * MESH_N], &s_re[y * PAD_N], MESH_N * sizeof(float));
    }
}

/* Acceleration from all disk matter. Outside the mesh it acts as one point mass: no walls. */
static void mesh_accel(float x, float y, float *ax, float *ay)
{
    uint32_t c; float fx, fy;
    if (!mesh_at(x, y, &c, &fx, &fy)) {
        const float dx = s_comx - x, dy = s_comy - y, d2 = dx * dx + dy * dy + 1.0f;
        const float f = s_mtot / (d2 * sqrtf(d2));
        *ax = f * dx; *ay = f * dy;
        return;
    }
    const float w[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
    const uint32_t off[4] = {0U, 1U, MESH_N, MESH_N + 1U};
    *ax = 0.0f; *ay = 0.0f;
    for (uint32_t k = 0U; k < 4U; k++) {
        const uint32_t n = c + off[k];
        *ax -= w[k] * (s_pot[n + 1U] - s_pot[n - 1U]) / (2.0f * CELL);
        *ay -= w[k] * (s_pot[n + MESH_N] - s_pot[n - MESH_N]) / (2.0f * CELL);
    }
}

/* Halo and black hole pull on one particle; the equal and opposite pull goes to the core. */
static void core_pull(const part_t *p, float *ax, float *ay)
{
    for (uint32_t k = 0U; k < s_ncore; k++) {
        core_t *c = &s_core[k];
        if (!c->alive) { continue; }
        const float dx = c->x - p->x, dy = c->y - p->y;
        const float d = sqrtf(dx * dx + dy * dy) + 1.0e-6f, s2 = d * d + 0.01f;
        const float g = c->halo / ((d + c->a) * (d + c->a) * d) + c->bh / (s2 * sqrtf(s2));
        const float mass = c->halo + c->bh + 1.0e-6f;
        *ax += g * dx; *ay += g * dy;
        c->ax -= g * dx * p->m / mass; c->ay -= g * dy * p->m / mass;
    }
}

/* Halo-halo gravity plus dynamical friction, both as equal and opposite momentum changes. */
static void core_pair(core_t *a, core_t *b)
{
    const float ma = a->halo + a->bh, mb = b->halo + b->bh;
    const float dx = b->x - a->x, dy = b->y - a->y, d = sqrtf(dx * dx + dy * dy) + 1.0e-6f;
    const float soft = a->a + b->a + 0.1f, f = ma * mb / ((d + 0.5f * soft) * (d + 0.5f * soft));
    const float overlap = expf(-(d * d) / (soft * soft)), mu = ma * mb / (ma + mb);
    const float jx = f * dx / d + 0.25f * overlap * mu * (b->u - a->u);
    const float jy = f * dy / d + 0.25f * overlap * mu * (b->v - a->v);
    a->ax += jx / ma; a->ay += jy / ma; b->ax -= jx / mb; b->ay -= jy / mb;
    const float du = b->u - a->u, dv = b->v - a->v;
    if ((d < 0.25f) && ((du * du + dv * dv) < (2.0f * (ma + mb) / soft))) {   /* bound and touching: merge */
        const float wa = ma / (ma + mb), wb = 1.0f - wa;
        a->x = wa * a->x + wb * b->x; a->y = wa * a->y + wb * b->y;
        a->u = wa * a->u + wb * b->u; a->v = wa * a->v + wb * b->v;
        a->ax = wa * a->ax + wb * b->ax; a->ay = wa * a->ay + wb * b->ay;
        a->a = wa * a->a + wb * b->a; a->halo += b->halo; a->bh += b->bh; b->alive = false;
    }
}

/* ---- gas: smoothed particle hydrodynamics ---- */
static uint32_t hash_cell(float x, float y)
{
    const float u = (x + 0.5f * BOX) / SPH_H, v = (y + 0.5f * BOX) / SPH_H;
    if (!((u >= 1.0f) && (v >= 1.0f) && (u < (float)(HASH_N - 1U)) && (v < (float)(HASH_N - 1U)))) { return 0U; }
    return (uint32_t)v * HASH_N + (uint32_t)u;
}

static void hash_build(void)        /* counting sort; cell 0 holds gas outside the grid */
{
    memset(s_start, 0, sizeof s_start); memset(s_fill, 0, sizeof s_fill);
    s_ngas = 0U;
    for (uint32_t i = 0U; i < s_n; i++) {
        if (s_p[i].kind != (uint8_t)KIND_GAS) { continue; }
        s_gid[s_ngas] = i;
        s_start[hash_cell(s_p[i].x, s_p[i].y) + 1U]++;
        s_ngas++;
    }
    for (uint32_t c = 1U; c <= HASH_N * HASH_N; c++) { s_start[c] += s_start[c - 1U]; }
    for (uint32_t k = 0U; k < s_ngas; k++) {
        const uint32_t i = s_gid[k], c = hash_cell(s_p[i].x, s_p[i].y);
        s_order[s_start[c] + s_fill[c]] = i;
        s_fill[c]++;
    }
}

static uint32_t neighbours(uint32_t i, uint32_t *out)
{
    const uint32_t c = hash_cell(s_p[i].x, s_p[i].y);
    uint32_t n = 0U;
    if (c == 0U) { return 0U; }
    for (uint32_t r = 0U; r < 3U; r++) {
        const uint32_t first = c + r * HASH_N - HASH_N - 1U;
        for (uint32_t k = s_start[first]; (k < s_start[first + 3U]) && (n < NB_MAX); k++) {
            out[n] = s_order[k];
            n++;
        }
    }
    return n;
}

static void sph_density(void)
{
    const float norm = 10.0f / (3.14159265f * SPH_H * SPH_H * SPH_H * SPH_H * SPH_H);
    uint32_t nb[NB_MAX];
    for (uint32_t k = 0U; k < s_ngas; k++) {
        const uint32_t i = s_gid[k], n = neighbours(i, nb);
        float rho = s_p[i].m * norm * SPH_H * SPH_H * SPH_H;
        for (uint32_t j = 0U; j < n; j++) {
            const float dx = s_p[i].x - s_p[nb[j]].x, dy = s_p[i].y - s_p[nb[j]].y, r2 = dx * dx + dy * dy;
            if ((nb[j] == i) || (r2 >= SPH_H * SPH_H)) { continue; }
            const float q = SPH_H - sqrtf(r2);
            rho += s_p[nb[j]].m * norm * q * q * q;
        }
        s_rho[i] = rho;
    }
}

static float sound2(const part_t *p) { return 0.004f + 0.08f * p->heat; }

static void sph_forces(void)
{
    const float grad = 30.0f / (3.14159265f * SPH_H * SPH_H * SPH_H * SPH_H * SPH_H);
    uint32_t nb[NB_MAX];
    for (uint32_t k = 0U; k < s_ngas; k++) {
        const uint32_t i = s_gid[k], n = neighbours(i, nb);
        const part_t *a = &s_p[i];
        float ax = 0.0f, ay = 0.0f;
        for (uint32_t j = 0U; j < n; j++) {
            const part_t *b = &s_p[nb[j]];
            const float dx = a->x - b->x, dy = a->y - b->y, r2 = dx * dx + dy * dy;
            if ((nb[j] == i) || (r2 >= SPH_H * SPH_H) || (r2 < 1.0e-10f)) { continue; }
            const float r = sqrtf(r2), q = SPH_H - r, rv = dx * (a->u - b->u) + dy * (a->v - b->v);
            const float mu = (rv < 0.0f) ? SPH_H * rv / (r2 + 0.01f * SPH_H * SPH_H) : 0.0f;
            const float cs = 0.5f * (sqrtf(sound2(a)) + sqrtf(sound2(b)));
            const float visc = (-1.0f * cs * mu + 2.0f * mu * mu) / (0.5f * (s_rho[i] + s_rho[nb[j]]));
            /* s is identical for both partners, so capping it keeps action = reaction */
            const float s = (sound2(a) / s_rho[i] + sound2(b) / s_rho[nb[j]] + visc) * grad * q * q / r;
            const float f = b->m * minf(s, PAIR_MAX / (r * 0.5f * (a->m + b->m)));
            ax += f * dx; ay += f * dy;
        }
        s_gax[i] = ax; s_gay[i] = ay;
    }
}

/* ---- stellar life cycle ---- */
static void explode(uint32_t i)
{
    uint32_t nb[NB_MAX];
    part_t *s = &s_p[i];
    s->kind = (uint8_t)KIND_GAS; s->heat = 1.0f; s->massive = 0U; s->age = 0.0f;
    s->gen = (uint8_t)((s->gen < 250U) ? (s->gen + 1U) : s->gen);
    s_supernovae++;
    const uint32_t n = neighbours(i, nb);
    for (uint32_t j = 0U; j < n; j++) {       /* push the surrounding gas; the star recoils */
        part_t *b = &s_p[nb[j]];
        const float dx = b->x - s->x, dy = b->y - s->y, d = sqrtf(dx * dx + dy * dy);
        if ((nb[j] == i) || (d >= SPH_H) || (d < 1.0e-5f) || (b->kind != (uint8_t)KIND_GAS)) { continue; }
        const float kick = 0.12f * (1.0f - d / SPH_H);
        b->u += kick * dx / d; b->v += kick * dy / d; b->heat = minf(b->heat + 0.25f, 1.0f);
        s->u -= kick * dx / d * b->m / s->m; s->v -= kick * dy / d * b->m / s->m;
    }
}

static void life_cycle(uint32_t i)
{
    part_t *p = &s_p[i];
    p->age += DT;
    if (p->kind == (uint8_t)KIND_STAR) {
        if ((p->massive != 0U) && (p->age > SN_DELAY)) { explode(i); }
        return;
    }
    p->heat *= 0.985f;                                     /* radiative cooling */
    if ((s_rho[i] > SF_RHO) && (p->heat < 0.1f) && (p->age > 0.5f) && (frand() < 0.15f * DT * sqrtf(s_rho[i] / SF_RHO))) {
        p->kind = (uint8_t)KIND_STAR; p->age = 0.0f; p->massive = (frand() < 0.35f) ? 1U : 0U;
        if (p->gen > 0U) { s_reborn++; }
    }
}

static void accrete(uint32_t i)
{
    part_t *p = &s_p[i];
    for (uint32_t k = 0U; k < s_ncore; k++) {
        core_t *c = &s_core[k];
        const float dx = p->x - c->x, dy = p->y - c->y;
        if (!c->alive || (c->bh <= 0.0f) || ((dx * dx + dy * dy) > (BH_REACH * BH_REACH))) { continue; }
        const float m = c->halo + c->bh + p->m;
        c->u += p->m * (p->u - c->u) / m; c->v += p->m * (p->v - c->v) / m;
        c->bh += p->m; p->kind = (uint8_t)KIND_DEAD;
        return;
    }
}

static void galaxy_step(void)
{
    mesh_solve(); hash_build(); sph_density(); sph_forces();
    for (uint32_t k = 0U; k < s_ncore; k++) { s_core[k].ax = 0.0f; s_core[k].ay = 0.0f; }
    for (uint32_t i = 0U; i < s_n; i++) {
        part_t *p = &s_p[i];
        if (p->kind == (uint8_t)KIND_DEAD) { continue; }
        float ax, ay;
        mesh_accel(p->x, p->y, &ax, &ay);
        core_pull(p, &ax, &ay);
        if (p->kind == (uint8_t)KIND_GAS) { ax += s_gax[i]; ay += s_gay[i]; }
        p->u += ax * DT; p->v += ay * DT; p->x += p->u * DT; p->y += p->v * DT;
    }
    for (uint32_t a = 0U; a < s_ncore; a++) {
        for (uint32_t b = a + 1U; b < s_ncore; b++) {
            if (s_core[a].alive && s_core[b].alive) { core_pair(&s_core[a], &s_core[b]); }
        }
    }
    for (uint32_t k = 0U; k < s_ncore; k++) {
        core_t *c = &s_core[k];
        if (!c->alive) { continue; }
        c->u += c->ax * DT; c->v += c->ay * DT; c->x += c->u * DT; c->y += c->v * DT;
    }
    for (uint32_t i = 0U; i < s_n; i++) {
        if (s_p[i].kind == (uint8_t)KIND_DEAD) { continue; }
        life_cycle(i);
        if (s_p[i].kind == (uint8_t)KIND_GAS) { accrete(i); }
    }
    s_step++;
}

/* ---- initial galaxies ---- */
static core_t *add_core(float x, float y, float u, float v, float halo, float a, float bh)
{
    uint32_t k = 0U;
    while ((k < s_ncore) && s_core[k].alive) { k++; }
    if (k >= CORE_MAX) { return NULL; }
    if (k == s_ncore) { s_ncore++; }
    s_core[k] = (core_t){ .x = x, .y = y, .u = u, .v = v, .halo = halo, .a = a, .bh = bh, .alive = true };
    return &s_core[k];
}

/* Exponential disk: radius density R e^{-R/Rd}. Velocities are set afterwards from the real forces. */
static void add_disk(const core_t *c, float rd, float mass)
{
    for (uint32_t i = 0U; (i < STARS_PER + GAS_PER) && (s_n < P_MAX); i++) {
        const bool gas = (i >= STARS_PER);
        float r = -rd * logf((frand() + 1.0e-6f) * (frand() + 1.0e-6f)) * (gas ? 1.25f : 1.0f);
        if (r > 6.0f * rd) { r = 6.0f * rd * sqrtf(frand()); }        /* rare tail: spread, not a ring */
        const float th = TWO_PI * frand();
        s_p[s_n] = (part_t){ .x = c->x + r * cosf(th), .y = c->y + r * sinf(th), .m = mass / (float)(STARS_PER + GAS_PER),
                             .age = 4.0f + 20.0f * frand(), .kind = (uint8_t)(gas ? KIND_GAS : KIND_STAR) };
        s_n++;
    }
}

/* Circular speed from the measured radial pull, plus random motion for Toomre stability (Q about 1.3). */
static void spin_disk(const core_t *c, uint32_t first, uint32_t last, float rd, float mass, float spin)
{
    for (uint32_t i = first; i < last; i++) {
        part_t *p = &s_p[i];
        const float dx = p->x - c->x, dy = p->y - c->y, r = sqrtf(dx * dx + dy * dy) + 1.0e-4f;
        float ax, ay;
        mesh_accel(p->x, p->y, &ax, &ay);
        const float s2 = r * r + 0.01f;
        const float inward = -(ax * dx + ay * dy) / r + c->halo / ((r + c->a) * (r + c->a)) + c->bh * r / (s2 * sqrtf(s2));
        const float vc = sqrtf(fmaxf(inward * r, 0.0f));
        const float sigma_d = mass / (TWO_PI * rd * rd) * expf(-r / rd), kappa = 1.4f * vc / r + 1.0e-3f;
        const float disp = (p->kind == (uint8_t)KIND_GAS) ? 0.0f : minf(1.3f * 3.36f * sigma_d / kappa, 0.25f * vc);
        const float g = sqrtf(-2.0f * logf(frand() + 1.0e-6f)), ph = TWO_PI * frand();
        p->u = c->u - spin * vc * dy / r + disp * g * cosf(ph);
        p->v = c->v + spin * vc * dx / r + disp * g * sinf(ph);
    }
}

static void galaxies_init(scene_e scene)
{
    s_n = 0U; s_ncore = 0U;
    const bool two = (scene == SCENE_MERGER);
    const core_t *a = add_core(two ? -5.0f : 0.0f, two ? -1.8f : 0.0f, two ? 0.28f : 0.0f, 0.0f, 4.0f, 1.6f, 0.04f);
    const core_t *b = two ? add_core(5.0f, 1.8f, -0.385f, 0.0f, 2.9f, 1.3f, 0.025f) : NULL;
    if (a == NULL) { return; }
    add_disk(a, 1.0f, two ? 0.9f : 1.2f);
    const uint32_t split = s_n;
    if (b != NULL) { add_disk(b, 0.8f, 0.65f); }
    mesh_solve();
    spin_disk(a, 0U, split, 1.0f, two ? 0.9f : 1.2f, 1.0f);
    if (b != NULL) { spin_disk(b, split, s_n, 0.8f, 0.65f, 1.0f); }
}

/* ---- drawing ---- */
static void splat(float x, float y, float r, float g, float b)
{
    if (!((x >= 0.0f) && (y >= 0.0f) && (x < (float)(SCR_W - 1U)) && (y < (float)(SCR_H - 1U)))) { return; }
    const uint32_t i = (uint32_t)x, j = (uint32_t)y, o = j * SCR_W + i;
    const float fx = x - (float)i, fy = y - (float)j;
    const float w[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
    const uint32_t off[4] = {0U, 1U, SCR_W, SCR_W + 1U};
    for (uint32_t k = 0U; k < 4U; k++) {
        s_acc[0][o + off[k]] += r * w[k]; s_acc[1][o + off[k]] += g * w[k]; s_acc[2][o + off[k]] += b * w[k];
    }
}

static uint32_t rgba(float r, float g, float b)
{
    return 0xFF000000U | ((uint32_t)minf(b, 255.0f) << 16U) | ((uint32_t)minf(g, 255.0f) << 8U) | (uint32_t)minf(r, 255.0f);
}

static void black_hole(float cx, float cy, float rad)
{
    const float out = rad + 3.0f;
    if (!((cx > -out) && (cy > -out) && (cx < (float)SCR_W + out) && (cy < (float)SCR_H + out))) { return; }
    for (int32_t y = (int32_t)(cy - out); y <= (int32_t)(cy + out); y++) {
        for (int32_t x = (int32_t)(cx - out); x <= (int32_t)(cx + out); x++) {
            if ((x < 0) || (y < 0) || (x >= (int32_t)SCR_W) || (y >= (int32_t)SCR_H)) { continue; }
            const float d = hypotf((float)x - cx, (float)y - cy);
            if (d < rad) { s_pix[(uint32_t)y * SCR_W + (uint32_t)x] = 0xFF000000U; }
            else if (d < out) { s_pix[(uint32_t)y * SCR_W + (uint32_t)x] = rgba(255.0f, 190.0f, 110.0f); }
            else { /* sky */ }
        }
    }
}

static void draw_galaxies(void)
{
    const float sc = 45.0f * s_zoom;
    memset(s_acc, 0, sizeof s_acc);
    for (uint32_t i = 0U; i < s_n; i++) {
        const part_t *p = &s_p[i];
        if (p->kind == (uint8_t)KIND_DEAD) { continue; }
        const float x = 640.0f + (p->x - s_cam_x) * sc, y = 360.0f + (p->y - s_cam_y) * sc;
        if (p->kind == (uint8_t)KIND_GAS) {
            const float dense = minf(s_rho[i] / SF_RHO, 1.0f), h = p->heat;
            splat(x, y, 0.16f + 0.55f * dense * dense + 1.2f * h * h, 0.13f + 0.07f * dense + 0.6f * h * h * h, 0.55f + 0.25f * dense + 0.25f * h * h * h);
        } else if (p->age < 3.0f) {
            const float k = 1.0f - p->age / 3.0f;
            splat(x, y, 0.16f + 0.4f * k, 0.14f + 0.75f * k, 0.10f + 1.8f * k);
        } else {
            splat(x, y, 0.19f, 0.14f, 0.09f);
        }
    }
    for (uint32_t i = 0U; i < PIXELS; i++) {
        s_pix[i] = rgba(255.0f * s_acc[0][i] / (0.42f + s_acc[0][i]), 255.0f * s_acc[1][i] / (0.42f + s_acc[1][i]),
                        255.0f * s_acc[2][i] / (0.42f + s_acc[2][i]));
    }
    for (uint32_t k = 0U; k < s_ncore; k++) {
        const core_t *c = &s_core[k];
        if (!c->alive || (c->bh <= 0.0f)) { continue; }
        black_hole(640.0f + (c->x - s_cam_x) * sc, 360.0f + (c->y - s_cam_y) * sc, (0.03f + 0.12f * sqrtf(c->bh)) * sc);
    }
}

/* ---- interface ---- */
EMSCRIPTEN_KEEPALIVE void reset(int32_t scene, uint32_t seed)
{
    if ((scene < 0) || (scene >= (int32_t)SCENE_COUNT)) { return; }
    s_scene = (scene_e)scene; s_rng = (seed != 0U) ? seed : 1U;
    s_step = 0U; s_reborn = 0U; s_supernovae = 0U; s_zoom = 1.0f;
    s_cam_x = 0.0f; s_cam_y = 0.0f;
    memset(s_rho, 0, sizeof s_rho);
    galaxies_init(s_scene);
}

EMSCRIPTEN_KEEPALIVE uint32_t *frame(int32_t steps)
{
    const double t0 = emscripten_get_now();
    for (int32_t k = 0; (k < steps) && (k < 8); k++) {
        galaxy_step();
        if ((emscripten_get_now() - t0) > 40.0) { break; }
    }
    draw_galaxies();
    return s_pix;
}

/* dx, dy in screen pixels of the 1280x720 image. */
EMSCRIPTEN_KEEPALIVE void pan(float dx, float dy)
{
    const float sc = 45.0f * s_zoom;
    s_cam_x -= dx / sc; s_cam_y -= dy / sc;
}

EMSCRIPTEN_KEEPALIVE void zoom(float f) { s_zoom = fminf(fmaxf(s_zoom * f, 0.25f), 12.0f); }

/* Fire a free black hole from screen point (x, y) with a drag of (dx, dy) pixels. */
EMSCRIPTEN_KEEPALIVE void launch(float x, float y, float dx, float dy)
{
    const float sc = 45.0f * s_zoom;
    (void)add_core(s_cam_x + (x - 640.0f) / sc, s_cam_y + (y - 360.0f) / sc, dx / sc * 0.4f, dy / sc * 0.4f, 0.0f, 0.1f, 0.5f);
}

/* 0 supernovae, 1 stars born from supernova debris, 2 live gas, 3 cores, 4 step */
EMSCRIPTEN_KEEPALIVE int32_t stat_of(int32_t k)
{
    uint32_t cores = 0U;
    for (uint32_t i = 0U; i < s_ncore; i++) { cores += s_core[i].alive ? 1U : 0U; }
    const uint32_t v[5] = {s_supernovae, s_reborn, s_ngas, cores, s_step};
    return ((k >= 0) && (k < 5)) ? (int32_t)v[k] : 0;
}

EM_JS(void, page, (void), {
    document.head.insertAdjacentHTML("beforeend", '<meta name="viewport" content="width=device-width,initial-scale=1">');
    document.body.innerHTML = '<style>body{margin:0;background:#000;overflow:hidden;font:14px system-ui;color:#789}canvas{display:block;width:100vw;height:100dvh;object-fit:cover;touch-action:none}nav{position:fixed;bottom:8px;left:0;right:0;display:flex;flex-wrap:wrap;gap:6px;justify-content:center}button{font:inherit;color:#eee;background:#0009;border:1px solid #456;border-radius:20px;padding:9px 14px}p{position:fixed;top:4px;left:8px;margin:0;font-size:12px}</style><canvas width="1280" height="720"></canvas><p></p><nav><button>Galaxy collision</button><button>One galaxy</button><button>Throw black hole</button><button>Pause</button><button>Speed 1x</button></nav>';
    const cv = document.querySelector("canvas"), ctx = cv.getContext("2d"), img = ctx.createImageData(1280, 720);
    const b = document.querySelectorAll("button"), info = document.querySelector("p"), pts = new Map();
    let run = 1, rate = 1, seed = 7, scene = 0, tool = false, aim = null, n = 0;
    const k = () => 1 / Math.max(cv.clientWidth / 1280, cv.clientHeight / 720);
    const at = e => [640 + (e.clientX - cv.clientWidth / 2) * k(), 360 + (e.clientY - cv.clientHeight / 2) * k()];
    const start = s => { scene = s; Module._reset(s, ++seed); };
    [0, 1].forEach(s => b[s].onclick = () => start(s));
    b[2].onclick = () => { tool = !tool; b[2].style.borderColor = tool ? "#fc4" : ""; };
    b[3].onclick = () => { run ^= 1; b[3].textContent = run ? "Pause" : "Resume"; };
    b[4].onclick = () => { rate = rate === 8 ? 1 : rate * 2; b[4].textContent = "Speed " + rate + "x"; };
    cv.onpointerdown = e => {
        cv.setPointerCapture(e.pointerId);
        if (tool) aim = at(e);
        else pts.set(e.pointerId, [e.clientX, e.clientY]);
    };
    cv.onpointerup = e => {
        if (aim) { const p = at(e); Module._launch(aim[0], aim[1], p[0] - aim[0], p[1] - aim[1]); aim = null; }
        pts.delete(e.pointerId);
    };
    cv.onpointercancel = e => { aim = null; pts.delete(e.pointerId); };
    cv.onpointermove = e => {
        const o = pts.get(e.pointerId);
        if (!o) return;
        const other = [...pts].find(p => p[0] !== e.pointerId);
        if (other) Module._zoom(Math.hypot(e.clientX - other[1][0], e.clientY - other[1][1]) / Math.max(Math.hypot(o[0] - other[1][0], o[1] - other[1][1]), 1));
        else Module._pan((e.clientX - o[0]) * k(), (e.clientY - o[1]) * k());
        pts.set(e.pointerId, [e.clientX, e.clientY]);
    };
    cv.addEventListener("wheel", e => { e.preventDefault(); Module._zoom(Math.exp(-e.deltaY * 0.0015)); }, { passive: false });
    const loop = () => {
        const p = Module._frame(run * rate);
        img.data.set(HEAPU8.subarray(p, p + img.data.length));
        ctx.putImageData(img, 0, 0);
        if (++n % 20 === 0) info.textContent = "supernovae " + Module._stat_of(0) + "  |  stars reborn from debris " + Module._stat_of(1);
        requestAnimationFrame(loop);
    };
    loop();
});

int main(void)
{
    green_init();
    reset((int32_t)SCENE_MERGER, 7U);
#ifndef HEADLESS
    page();
#endif
    return 0;
}
