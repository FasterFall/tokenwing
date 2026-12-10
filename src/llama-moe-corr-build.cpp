// The correction builder: when --moe-stream-correction resolves to nothing (a raw model file, or the word `auto`
// with no file next to the model) the run fits the ridge correction on the machine itself: the first few thousand
// decode words are sampled - the guess input x the engine actually guesses on (the pred-input slot) and the target
// router's real logits minus the plain guess logits (the record slots) - written to a standard correction file
// (tokenwing-tools/correction/correction_file.py) next to the model, and the run then loads it and uses it, the way
// a provided model's trained file is loaded and used.
//
// The maths is make_correction.py's, solved in the row-dual form. Per pair (target X, lead d), source L = X - d:
// x = vec_L (on models whose FFN norm has a gain: x0 = vec_L / g_{L+1}), Delta = rlogits_X - (the lead's recorded
// guess logits). The ridge fit (X'X + lam I) B = X' Delta equals B = X' (X X' + lam I_m)^-1 X Delta (push-through),
// so with the few thousand sampled rows m << n_embd the solve is an m x m Cholesky instead of an n x n one. Two
// folds by sample parity; for every lam in the grid the fit runs on one fold and the other fold's held-out squared
// error is closed form: e = ||Delta'||^2 - 2 (X B):Delta' + ||X B||^2 on the held-out rows. A pair is written when
// the best lam beats the plain guess by 2 %; its final B is fitted on all rows; pairs that fail stay out of the file
// and keep the plain guess, as the trained file's gate does. (The trained file gates on picked experts against the
// pool state of its recordings; held-out logit error is this builder's stand-in - same effect, and it needs no
// recordings, only the word stream the engine already stages for --moe-stream-record / --moe-stream-pred-input.)
//
// The decode path only memcpys one word's rows into a ring block; the worker thread transposes them into the row
// arrays and does all the algebra once the sampling is closed. RAM: llama_moe_corr_build_bytes (the rows plus the
// ring); --moe-stream-ram's plan counts them.

#include "llama-moe-correction.h"
#include "llama-moe-corr-file.h"
#include "llama-moe-stream.h"

#include "llama-impl.h"
#include "llama-model.h"

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cinttypes>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

static const float CORR_LAM[4]      = { 1e-3f, 1e-2f, 1e-1f, 1.0f };  // make_correction.py's grid middle; the low-sample folds need the coarse end too
static const int   CORR_NF          = 2;                              // folds by sample parity
static const int   CORR_LEADS_CAP   = 2;                              // leads 1..2, capped by the run's lookahead
static const int   CORR_BLOCK_WORDS = 32;
static const int   CORR_RING_BLOCKS = 4;
static const int   CORR_STRIDE      = 4;                              // one sampled row in this many decode words
static const double CORR_GATE       = 0.98;                           // held-out SSE must fall this much
static const uint64_t CORR_ALIGN    = 4096;

struct llama_moe_corr_builder::xslot {
    int32_t L = -1;      // the source layer
    int32_t d = 0;       // hc models: 1 (vec) or 2 (vec2); gain-norm models: 0, the shared x0
};

struct llama_moe_corr_builder::pair_fit {
    int32_t X = -1, d = 1, L = -1;
    int32_t xk = 0;
    std::vector<float> Bt;                 // [n_expert*n_embd] when written
    float   lam_rel = 0.0f;
    double  sse_best = 0.0, sse_plain = 0.0;
    int64_t rows = 0;
    bool    written = false;
};

struct llama_moe_corr_builder::block {
    std::vector<float>   x;    // [row][slot][n_embd]
    std::vector<float>   dl;   // [row][pair][n_expert]
    std::vector<int64_t> w;    // word index per row
    size_t n = 0;
};

llama_moe_corr_builder::llama_moe_corr_builder(llama_moe_stream & ms_, const llama_model & model_,
                                               std::string out_path_, int64_t words_) :
    ms(&ms_), model(&model_), out_path(std::move(out_path_)) {

    n_embd   = (int64_t) ms->n_embd;
    n_expert = (int64_t) ms->n_expert_total;

    const llama_model_base & mb = static_cast<const llama_model_base &>(model_);

    // the norm kind of the streamed MoE layers decides the x rule (the loader of a correction file checks the same)
    hc_norm = true;
    for (int32_t X : ms->il_of_moe) {
        if ((size_t) X < mb.layers.size() && mb.layers[X].ffn_norm != nullptr) {
            hc_norm = false;
            break;
        }
    }

    lead_cap = std::min<int32_t>(CORR_LEADS_CAP, std::max<int32_t>(1, ms->lookahead));

    for (int32_t X : ms->il_of_moe) {
        for (int32_t d = 1; d <= lead_cap; d++) {
            const int32_t L = X - d;
            if (L < 0 || !ms->layer(X) || (!ms->layer(L) && !ms->ws_src(L))) {
                continue;   // the guess of X is made at L: both must take part
            }

            pair_fit p;
            p.X = X; p.d = d; p.L = L;

            const int32_t sd = hc_norm ? d : 0;
            p.xk = -1;
            for (size_t i = 0; i < xs.size(); i++) {
                if (xs[i].L == L && xs[i].d == sd) {
                    p.xk = (int32_t) i;
                    break;
                }
            }
            if (p.xk < 0) {
                xslot s;
                s.L = L; s.d = sd;
                xs.push_back(s);
                p.xk = (int32_t) (xs.size() - 1);
            }
            pairs.push_back(p);
        }
    }

    words_target = words_ > 0 ? (size_t) words_ : 6144;

    // the gain rows of the x0 = vec / g_{L+1} rule, read once (F32 norms; the correction loader demands the same)
    if (!hc_norm) {
        gain.assign(std::max<size_t>(1, xs.size())*(size_t) n_embd, 1.0f);
        for (size_t i = 0; i < xs.size(); i++) {
            const int32_t GX = xs[i].L + 1;
            if ((size_t) GX < mb.layers.size() && mb.layers[GX].ffn_norm != nullptr &&
                    mb.layers[GX].ffn_norm->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(mb.layers[GX].ffn_norm, &gain[i*n_embd], 0, (size_t) n_embd*sizeof(float));
            }
        }
    }
}

size_t llama_moe_corr_build_bytes(int64_t n_moe_streamed, int64_t n_embd, int64_t n_expert, int32_t lead_max, int64_t words) {
    const int32_t lm = std::min<int32_t>(CORR_LEADS_CAP, std::max<int32_t>(1, lead_max));
    const size_t cap = (words > 0 ? (size_t) words : 6144)/CORR_STRIDE + CORR_BLOCK_WORDS;
    const size_t slots = (size_t) n_moe_streamed*lm + 1;   // an upper bound of the x slots
    return  cap*slots*((size_t) n_embd + n_expert)*sizeof(float)                                   // the rows
          + (size_t) CORR_RING_BLOCKS*CORR_BLOCK_WORDS*slots*((size_t) n_embd + n_expert)*sizeof(float)   // the ring
          + (size_t) cap*slots;   // the pair-valid bytes
}

bool llama_moe_corr_builder::start() {
    if (pairs.empty()) {
        fprintf(stderr, "llama_moe_corr_build: off: this run streams no MoE layer whose guess another streamed layer feeds\n");
        return false;
    }

    rows_cap = (words_target/CORR_STRIDE) + CORR_BLOCK_WORDS;

    X.assign(xs.size()*rows_cap*n_embd, 0.0f);
    Dl.assign(pairs.size()*rows_cap*n_expert, 0.0f);
    valid.assign(pairs.size()*rows_cap, 1);

    ring.resize(CORR_RING_BLOCKS);
    for (auto & b : ring) {
        b.x.assign((size_t) CORR_BLOCK_WORDS*xs.size()*n_embd, 0.0f);
        b.dl.assign((size_t) CORR_BLOCK_WORDS*pairs.size()*n_expert, 0.0f);
        b.w.assign(CORR_BLOCK_WORDS, 0);
    }
    for (int i = 0; i < CORR_RING_BLOCKS; i++) {
        free_blocks.push_back(&ring[i]);
    }

    worker = std::thread([this] { run(); });
    started.store(true);

    fprintf(stderr, "llama_moe_corr_build: no correction file to load: %zu pairs fitted from every %d-th of the first %zu decode words, "
                    "written to '%s' and used from the next graph build\n", pairs.size(), CORR_STRIDE, words_target, out_path.c_str());
    return true;
}

// one decode word, called by the last streamed layer's remap op (the graph's copies into the fixed host slots have
// run before it, the same point --moe-stream-record / --moe-stream-pred-input append at)
void llama_moe_corr_builder::word(const llama_moe_stream_layer * sl, const llama_moe_stream_wave * w, int64_t n_tok) {
    if (!started.load(std::memory_order_relaxed) || done_flag.load(std::memory_order_relaxed) ||
            stop.load(std::memory_order_relaxed) || sampling_closed.load(std::memory_order_relaxed)) {
        return;
    }

    if (w->w != 0 || n_tok != 1) {
        return;
    }

    if (last_il < 0) {
        for (const auto & s2 : ms->layers) {
            if (s2) {
                last_il = s2->il;
            }
        }
        if (last_il < 0) {
            return;
        }
    }

    if (sl->il != last_il) {
        return;
    }

    const int64_t w_ix = sl->c().n_tok;

    if (w_ix % CORR_STRIDE != 0) {
        return;
    }

    float * vec  = ms->pred_input_vec_mem;
    float * vec2 = ms->pred_input_vec2_mem;
    const float * lg = ms->rec_logit_mem;
    const float * rl = ms->rec_rlogit_mem;

    if (!vec || !lg || !rl) {
        return;
    }

    block * b;
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (!cur_blk) {
            if (free_blocks.empty()) {
                n_ring_dropped++;
                return;   // the worker is behind; the word is simply not sampled
            }
            cur_blk = free_blocks.back();
            free_blocks.pop_back();
            cur_blk->n = 0;
        }
        b = cur_blk;
    }

    const size_t r = b->n;
    for (size_t s = 0; s < xs.size(); s++) {
        const float * src = (xs[s].d == 2 && vec2) ? vec2 : vec;
        float * dst = &b->x[(r*xs.size() + s)*n_embd];
        std::memcpy(dst, src + (size_t) xs[s].L*n_embd, (size_t) n_embd*sizeof(float));
    }
    for (size_t i = 0; i < pairs.size(); i++) {
        const pair_fit & p = pairs[i];
        const float * f = lg + ms->rec_logits_offset(p.L, p.d);
        const float * q = rl + ms->rec_rlogits_offset(p.X);
        float * dst = &b->dl[(r*pairs.size() + i)*n_expert];
        for (int64_t e = 0; e < n_expert; e++) {
            dst[e] = q[e] - f[e];
        }
    }
    b->w[r] = w_ix;

    {
        std::lock_guard<std::mutex> lk(mtx);
        b->n++;
        if (b->n >= (size_t) CORR_BLOCK_WORDS) {
            ready_blocks.push_back(b);
            cur_blk = nullptr;
            if (nsamp.load(std::memory_order_relaxed) + (int64_t) b->n >= (int64_t) (words_target/CORR_STRIDE)) {
                sampling_closed.store(true);
            }
            cv_work.notify_one();
        }
    }
}

// ---- the worker ---------------------------------------------------------------------------------------------

void llama_moe_corr_builder::run() {
    bool drained = false;
    while (!drained && !stop.load(std::memory_order_relaxed)) {
        block * b = nullptr;
        bool tail = false;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_work.wait(lk, [this] {
                return stop.load(std::memory_order_relaxed) || !ready_blocks.empty() ||
                       (sampling_closed.load() && cur_blk && cur_blk->n > 0);
            });
            if (stop.load(std::memory_order_relaxed)) {
                return;
            }
            if (!ready_blocks.empty()) {
                b = ready_blocks.front();
                ready_blocks.pop_front();
            } else if (sampling_closed.load() && cur_blk && cur_blk->n > 0) {
                b = cur_blk;
                cur_blk = nullptr;
                tail = true;
            }
        }
        if (!b) {
            continue;
        }

        transpose_block(*b, nsamp.load(std::memory_order_relaxed));

        if (!tail) {
            std::lock_guard<std::mutex> lk(mtx);
            free_blocks.push_back(b);
        }
        nsamp.store(nsamp.load(std::memory_order_relaxed) + (int64_t) b->n);
        drained = sampling_closed.load() && [&] { std::lock_guard<std::mutex> lk(mtx); return ready_blocks.empty(); }();
    }

    if (stop.load(std::memory_order_relaxed)) {
        return;
    }

    const int64_t nrows = nsamp.load();

    if (!hc_norm) {
        // the x0 rule, applied once: x0_r = vec_r / g_{L+1}
        for (size_t s = 0; s < xs.size(); s++) {
            const float * g = &gain[s*n_embd];
            for (int64_t r = 0; r < nrows; r++) {
                float * x = &X[(s*rows_cap + r)*n_embd];
                for (int64_t i = 0; i < n_embd; i++) {
                    x[i] /= g[i];
                }
            }
        }
    }

    if (nrows < CORR_NF*8) {
        fprintf(stderr, "llama_moe_corr_build: only %lld sampled rows seen - not enough to fit, the plain guess keeps running\n",
                (long long) nrows);
        done_flag.store(true);
        return;
    }

    // the fit's own wall time: from when the sampled rows are all drained (solve() can still overlap the run's
    // remaining decode, so this is not added to any word)
    const auto t_fit = std::chrono::steady_clock::now();

    solve();

    if (!n_written) {
        fprintf(stderr, "llama_moe_corr_build: no pair's held-out error fell 2 %% under the plain guess: nothing written, "
                        "the plain guess keeps running\n");
        done_flag.store(true);
        return;
    }

    std::string err;
    if (!write_file(err)) {
        fprintf(stderr, "llama_moe_corr_build: fitted %zu pairs but the file failed: %s\n", n_written, err.c_str());
        done_flag.store(true);
        return;
    }

    // the row stores were the calibration's whole cost; give them back before the correction's tensors are allocated
    X.clear();  X.shrink_to_fit();
    Dl.clear(); Dl.shrink_to_fit();
    valid.clear(); valid.shrink_to_fit();
    ring.clear(); ring.shrink_to_fit();

    fprintf(stderr, "llama_moe_corr_build: %zu of %zu pairs fit on %lld sampled words in %.1f s -> '%s'\n",
            n_written, pairs.size(), (long long) nrows,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fit).count(), out_path.c_str());

    done_flag.store(true);
    enable_ready.store(true);
}

void llama_moe_corr_builder::transpose_block(block & b, int64_t at) {
    for (size_t s = 0; s < xs.size(); s++) {
        for (size_t r = 0; r < b.n; r++) {
            std::memcpy(&X[(s*rows_cap + at + (int64_t) r)*n_embd],
                        &b.x[(r*xs.size() + s)*n_embd], (size_t) n_embd*sizeof(float));
        }
    }
    for (size_t i = 0; i < pairs.size(); i++) {
        for (size_t r = 0; r < b.n; r++) {
            float * dst = &Dl[(i*rows_cap + at + (int64_t) r)*n_expert];
            std::memcpy(dst, &b.dl[(r*pairs.size() + i)*n_expert], (size_t) n_expert*sizeof(float));
            valid[i*rows_cap + at + r] = std::isnan(dst[0]) ? 0 : 1;   // the pair made no guess at that word
        }
    }
}

// ---- the fit -----------------------------------------------------------------------------------------------

static bool corr_chol(std::vector<double> & A, int64_t n);
static void corr_chol_solve(const std::vector<double> & A, std::vector<double> & C, int64_t n, int64_t nrhs);

// The push-through (dual) form of the ridge solve, per pair:
//
//     B = X' (X X' + lam I)^-1 Delta        ( (X'X + lam I)^-1 X' = X'(X X' + lam I)^-1 )
//
// The system is m x m in the fold's rows instead of n_embd x n_embd: a few hundred to a few thousand rows against a
// 2560-dimensional input makes the Gram form an n_embd^3 factorization per lam where this costs rows^3 once. The
// row-product X X' does not depend on lam, so it is built once per fold (corr_dual_prepare) and each lam only copies the
// Gram, shifts its diagonal and solves (corr_dual_fit). lam keeps make_correction.py's scale: rel * trace(X'X)/n_embd
// of the rows being fit. The held-out error sums over the other fold's rows directly.

struct corr_dual_prep {
    std::vector<int64_t> idx;        // sampled rows taken, in order
    std::vector<double>  M;          // X X' over them [m x m]
    std::vector<double>  Z;          // the Delta rows [m x n_expert]
};

static void corr_dual_prepare(const float * Xr, const float * Dr, const uint8_t * take, int64_t nrows,
                           int64_t nd, int64_t ne, corr_dual_prep & pr) {
    pr.idx.clear();
    for (int64_t r = 0; r < nrows; r++) {
        if (take[r]) {
            pr.idx.push_back(r);
        }
    }
    const int64_t m = (int64_t) pr.idx.size();
    pr.M.assign((size_t) m*m, 0.0);
    pr.Z.assign((size_t) m*ne, 0.0);
    for (int64_t a = 0; a < m; a++) {
        const float * xa = Xr + (size_t) pr.idx[a]*nd;
        double *      Ma = &pr.M[(size_t) a*m];
        for (int64_t c = a; c < m; c++) {
            const float * xc = Xr + (size_t) pr.idx[c]*nd;
            double s = 0.0;
            for (int64_t i = 0; i < nd; i++) {
                s += (double) xa[i]*xc[i];
            }
            Ma[c] = s;
            pr.M[(size_t) c*m + a] = s;
        }
        const float * da = Dr + (size_t) pr.idx[a]*ne;
        for (int64_t e = 0; e < ne; e++) {
            pr.Z[(size_t) a*ne + e] = (double) da[e];
        }
    }
}

// B from the prepared fold at an absolute lam: Bt[e][i] = sum_a X[a][i] * ((X X' + lam I)^-1 Delta)[a][e]
static bool corr_dual_fit(const corr_dual_prep & pr, const float * Xr, int64_t nd, int64_t ne,
                          double lam, std::vector<double> & Bt) {
    const int64_t m = (int64_t) pr.idx.size();
    if (m == 0) {
        return false;
    }
    std::vector<double> M = pr.M;
    std::vector<double> Z = pr.Z;
    for (int64_t a = 0; a < m; a++) {
        M[(size_t) a*m + a] += lam;
    }
    if (!corr_chol(M, m)) {
        return false;
    }
    corr_chol_solve(M, Z, m, ne);   // Y = (X X' + lam I)^-1 Delta_block

    Bt.assign((size_t) nd*ne, 0.0);
    for (int64_t a = 0; a < m; a++) {
        const float *  xa = Xr + (size_t) pr.idx[a]*nd;
        const double * ya = &Z[(size_t) a*ne];
        for (int64_t e = 0; e < ne; e++) {
            const double y = ya[e];
            if (y == 0.0) {
                continue;
            }
            double * be = &Bt[(size_t) e*nd];
            for (int64_t i = 0; i < nd; i++) {
                be[i] += y*(double) xa[i];
            }
        }
    }
    return true;
}

// the held-out squared error of Bt on the rows take: sum_r ||Delta_r - X_r B||^2, the dot over B's transposed rows
static double corr_heldout_sse(const float * Xr, const float * Dr, const uint8_t * take, int64_t nrows,
                               int64_t nd, int64_t ne, const std::vector<double> & Bt) {
    double sse = 0.0;
    for (int64_t r = 0; r < nrows; r++) {
        if (!take[r]) {
            continue;
        }
        const float * xr = Xr + (size_t) r*nd;
        const float * dr = Dr + (size_t) r*ne;
        for (int64_t e = 0; e < ne; e++) {
            const double * be = &Bt[(size_t) e*nd];
            double xb = 0.0;
            for (int64_t i = 0; i < nd; i++) {
                xb += (double) xr[i]*be[i];
            }
            const double d = (double) dr[e] - xb;
            sse += d*d;
        }
    }
    return sse;
}

static bool corr_chol(std::vector<double> & A, int64_t n) {
    // right-looking Cholesky, L in the lower triangle. At the top of step k the trailing block already carries every
    // earlier rank-1, so A[k][k] is L[k][k]^2 directly. A non-positive diagonal is not positive definite (lam is what
    // keeps the ridge system above zero).
    std::vector<double> col((size_t) n);
    for (int64_t k = 0; k < n; k++) {
        double * Ak = &A[(size_t) k*n];
        const double d = Ak[k];
        if (!(d > 0.0)) {
            return false;
        }
        const double sqrt_d = std::sqrt(d);
        const double inv = 1.0/sqrt_d;
        Ak[k] = sqrt_d;
        for (int64_t i = k + 1; i < n; i++) {
            const double lik = A[(size_t) i*n + k]*inv;
            A[(size_t) i*n + k] = lik;
            col[i] = lik;
        }
        // the trailing block drops the k-th rank-1, row-wise: A[i][j] -= L[i][k]*L[j][k] (k < j <= i)
        for (int64_t i = k + 1; i < n; i++) {
            double *       Ai  = &A[(size_t) i*n];
            const double   lik = Ai[k];
            for (int64_t j = k + 1; j <= i; j++) {
                Ai[j] -= lik*col[j];
            }
        }
    }
    return true;
}

// solve A X = C for the factored A (lower triangle, diagonal in A[i][i]): C is overwritten with X
static void corr_chol_solve(const std::vector<double> & A, std::vector<double> & C, int64_t n, int64_t nrhs) {
    for (int64_t i = 0; i < n; i++) {
        double * Ci = &C[(size_t) i*nrhs];
        for (int64_t j = 0; j < i; j++) {
            const double a = A[(size_t) i*n + j];
            if (a == 0.0) {
                continue;
            }
            const double * Cj = &C[(size_t) j*nrhs];
            for (int64_t e = 0; e < nrhs; e++) {
                Ci[e] -= a*Cj[e];
            }
        }
        const double d = A[(size_t) i*n + i];
        for (int64_t e = 0; e < nrhs; e++) {
            Ci[e] /= d;
        }
    }
    for (int64_t i = n - 1; i >= 0; i--) {
        double * Ci = &C[(size_t) i*nrhs];
        for (int64_t j = i + 1; j < n; j++) {
            const double a = A[(size_t) j*n + i];
            if (a == 0.0) {
                continue;
            }
            const double * Cj = &C[(size_t) j*nrhs];
            for (int64_t e = 0; e < nrhs; e++) {
                Ci[e] -= a*Cj[e];
            }
        }
        const double d = A[(size_t) i*n + i];
        for (int64_t e = 0; e < nrhs; e++) {
            Ci[e] /= d;
        }
    }
}

void llama_moe_corr_builder::solve() {
    n_written = 0;

    const int64_t ns = nsamp.load();

    // the pairs fit independently: a small pool, off the decode path (the worker thread runs the others).
    // a pair's tables are ~120 MiB of doubles, so the pool stays shallow on a machine already holding the model's pools
    const int n_thr = std::min(4, std::max(2, (int) std::thread::hardware_concurrency()/6));
    std::atomic<size_t> next_pair { 0 };
    std::atomic<size_t> written   { 0 };

    auto work = [&] {
        for (size_t pi = next_pair.fetch_add(1); pi < pairs.size(); pi = next_pair.fetch_add(1)) {
            pair_fit & p = pairs[pi];

            const float *   Xr = &X[(size_t) p.xk*rows_cap*n_embd];
            const float *   Dr = &Dl[pi*rows_cap*n_expert];
            const uint8_t * v  = &valid[pi*rows_cap];

            int64_t n_all = 0;
            for (int64_t r = 0; r < ns; r++) {
                n_all += v[r];
            }
            p.rows = n_all;
            if (n_all < CORR_NF*4) {
                continue;
            }

            // folds by sample parity. The row Gram of the valid rows and each fold's Delta are built once; a lam
            // only copies the Gram, shifts its diagonal and solves. lam scales with trace(X'X)/n_embd of the rows
            // being fit (the complement of the held-out fold), as make_correction.py does.
            std::vector<uint8_t>    take((size_t) ns);
            struct corr_dual_prep   pr[3];          // [0] even fold, [1] odd fold, [2] all valid rows
            double                  tr[2] = { 0.0, 0.0 };
            double                  plain = 0.0;

            for (int f = 0; f < CORR_NF; f++) {
                for (int64_t r = 0; r < ns; r++) {
                    take[r] = (uint8_t) ((r % CORR_NF) == f && v[r]);
                }
                corr_dual_prepare(Xr, Dr, take.data(), ns, n_embd, n_expert, pr[f]);
            }
            for (int64_t r = 0; r < ns; r++) {
                take[r] = (uint8_t) v[r];
            }
            corr_dual_prepare(Xr, Dr, take.data(), ns, n_embd, n_expert, pr[2]);   // the final fit's rows

            // lam scale: the diagonal sum of each fold's Gram, trace(X_f'X_f)/n_embd
            for (int f = 0; f < CORR_NF; f++) {
                const int64_t m = (int64_t) pr[f].idx.size();
                double      d = 0.0;
                for (int64_t a = 0; a < m; a++) {
                    d += pr[f].M[(size_t) a*m + a];
                }
                tr[f] = d/(double) n_embd;
            }
            const int64_t ma = (int64_t) pr[2].idx.size();
            double        da = 0.0;
            for (int64_t a = 0; a < ma; a++) {
                da += pr[2].M[(size_t) a*ma + a];
            }
            const double tr_all = da/(double) n_embd;

            for (int64_t r = 0; r < ns; r++) {
                if (!v[r]) {
                    continue;
                }
                const float * dr = Dr + (size_t) r*n_expert;
                for (int64_t e = 0; e < n_expert; e++) {
                    plain += (double) dr[e]*dr[e];
                }
            }

            double best     = -1.0;
            double best_lam = 0.0;
            std::vector<double> B;

            for (int li = 0; li < 4; li++) {
                double sse = 0.0;
                bool   ok  = true;
                for (int f = 0; f < CORR_NF && ok; f++) {
                    // fit the rows outside fold f: for two folds that is the other fold's prepared Gram
                    if (!corr_dual_fit(pr[1 - f], Xr, n_embd, n_expert, CORR_LAM[li]*tr[1 - f], B)) {
                        ok = false;
                        break;
                    }
                    for (int64_t r = 0; r < ns; r++) {
                        take[r] = (uint8_t) ((r % CORR_NF) == f && v[r]);
                    }
                    sse += corr_heldout_sse(Xr, Dr, take.data(), ns, n_embd, n_expert, B);
                }
                if (!ok) {
                    continue;
                }
                if (best < 0.0 || sse < best) {
                    best     = sse;
                    best_lam = CORR_LAM[li];
                }
            }
            if (best < 0.0) {
                continue;
            }

            p.sse_best  = best;
            p.sse_plain = plain;

            if (!(best < plain*CORR_GATE)) {
                continue;
            }

            if (!corr_dual_fit(pr[2], Xr, n_embd, n_expert, best_lam*tr_all, B) || std::isnan(B[0])) {
                continue;
            }

            p.Bt.assign((size_t) n_expert*n_embd, 0.0f);
            for (size_t k = 0; k < B.size(); k++) {
                p.Bt[k] = (float) B[k];
            }
            p.lam_rel = best_lam;
            p.written = true;
            written.fetch_add(1);
        }
    };

    std::vector<std::thread> ths;
    ths.reserve(n_thr);
    for (int i = 0; i < n_thr; i++) {
        ths.emplace_back(work);
    }
    for (auto & t : ths) {
        t.join();
    }

    n_written = written.load();
}

// ---- the file ---------------------------------------------------------------------------------------------

static void corr_sha_hex(const unsigned char * d, std::string & out) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out += hx[d[i] >> 4];
        out += hx[d[i] & 15];
    }
}

// sha256 over the router tensors of the layers, in correction_file.py's order and raw bytes:
// ffn_gate_inp.weight, exp_probs_b.bias when the model has it, ffn_norm.weight or hc_ffn_norm.weight
static std::string corr_router_sha(const llama_model_base & mb, const std::vector<int32_t> & layers, bool & hc,
                                   std::string & err) {
    sha256_t st;
    sha256_init(&st);
    hc = false;
    bool hc_set = false;

    auto upd = [&](const ggml_tensor * t) {
        const size_t n = ggml_nbytes(t);
        std::vector<unsigned char> tmp(std::min<size_t>(n ? n : 1, (size_t) (1u << 22)));
        for (size_t off = 0; off < n; off += tmp.size()) {
            const size_t c = std::min(tmp.size(), n - off);
            ggml_backend_tensor_get(t, tmp.data(), off, c);
            sha256_update(&st, tmp.data(), c);
        }
    };

    unsigned char dig[SHA256_DIGEST_SIZE];

    for (int32_t X : layers) {
        if (X < 0 || (size_t) X >= mb.layers.size()) {
            err = format("layer %d is not in the model", X);
            return "";
        }
        const llama_layer & L = mb.layers[X];
        if (L.ffn_gate_inp == nullptr || L.ffn_gate_inp->buffer == nullptr) {
            err = format("layer %d has no router tensor", X);
            return "";
        }
        const bool layer_hc = L.ffn_norm == nullptr && L.hc_ffn_norm != nullptr;
        if (!hc_set) {
            hc = layer_hc;
            hc_set = true;
        } else if (layer_hc != hc) {
            err = format("layer %d's norm kind differs from the layers before it", X);
            return "";
        }
        upd(L.ffn_gate_inp);
        if (L.ffn_exp_probs_b != nullptr) {
            upd(L.ffn_exp_probs_b);
        }
        const ggml_tensor * norm_t = hc ? L.hc_ffn_norm : L.ffn_norm;
        if (norm_t == nullptr || norm_t->buffer == nullptr) {
            err = format("layer %d has no %s tensor", X, hc ? "hc_ffn_norm" : "ffn_norm");
            return "";
        }
        upd(norm_t);
    }

    sha256_final(&st, dig);
    std::string s;
    corr_sha_hex(dig, s);
    return s;
}

bool llama_moe_corr_builder::write_file(std::string & err) {
    const llama_model_base & mb = static_cast<const llama_model_base &>(*model);
    const llama_hparams & hp = mb.hparams;

    std::vector<int32_t> moe_layers;
    for (uint32_t X = 0; X < hp.n_layer() + hp.n_layer_nextn; X++) {
        if ((size_t) X < mb.layers.size() && mb.layers[X].ffn_gate_inp != nullptr) {
            moe_layers.push_back((int32_t) X);
        }
    }

    bool file_hc = false;
    const std::string router = corr_router_sha(mb, moe_layers, file_hc, err);
    if (router.empty()) {
        return false;
    }

    std::vector<pair_fit *> keys;
    for (auto & p : pairs) {
        if (p.written) {
            keys.push_back(&p);
        }
    }
    std::sort(keys.begin(), keys.end(), [](const pair_fit * a, const pair_fit * b) {
        return a->X != b->X ? a->X < b->X : a->d < b->d;
    });

    const uint64_t nb = (uint64_t) n_expert*n_embd*sizeof(float);

    uint64_t payload_start = CORR_ALIGN*16;
    std::string js;
    uint64_t fsize = 0;
    unsigned char pdig[SHA256_DIGEST_SIZE];

    while (true) {
        json j;
        json m;
        m["arch"]          = mb.arch_name();
        m["n_layer"]       = (int64_t) (hp.n_layer() + hp.n_layer_nextn);
        m["n_expert"]      = n_expert;
        m["n_embd"]        = n_embd;
        m["layers"]        = moe_layers;
        m["router_sha256"] = router;
        m["hash_of"]       = std::string("sha256 over, for X in layers: blk.X.ffn_gate_inp.weight, optional blk.X.exp_probs_b.bias, blk.X.")
                           + (file_hc ? "hc_ffn_norm" : "ffn_norm") + ".weight (raw bytes)";
        j["format"] = 1;
        j["model"]  = m;
        j["fold"]   = file_hc
            ? std::string("W' = W_X + Bt  (applied to guess_in(X) = the hyper-connection FFN mixer output); lead d: source layer = X - d")
            : std::string("W' = W_X diag(g_X) + Bt  (applied to x0 = the normed base without gain); lead d: source layer = X - d");
        json pl = json::array();
        uint64_t off = payload_start;
        for (const pair_fit * p : keys) {
            json e;
            e["target"]  = p->X;
            e["lead"]    = p->d;
            e["source"]  = p->L;
            e["offset"]  = off;
            e["nbytes"]  = nb;
            e["shape"]   = json::array({ n_expert, n_embd });
            e["dtype"]   = "f32";
            e["lam_rel"] = p->lam_rel;
            e["rows"]    = p->rows;
            pl.push_back(e);
            off += nb;
        }
        j["pairs"]         = pl;
        j["payload_start"] = payload_start;
        j["file_size"]     = off;
        j["builder"]       = "tokenwing engine (--moe-stream-correction build)";
        j["gate"]          = json::object();
        j["gate"]["rule"]  = "a pair is written when its best held-out squared logit error is 2 % under the plain guess (the engine builder's stand-in for the trained pick gate)";

        sha256_t st;
        sha256_init(&st);
        for (const pair_fit * p : keys) {
            sha256_update(&st, (const unsigned char *) p->Bt.data(), nb);
        }
        sha256_final(&st, pdig);
        std::string ph;
        corr_sha_hex(pdig, ph);
        j["payload_sha256"] = ph;

        js = j.dump();
        fsize = off;
        if (64 + js.size() <= payload_start) {
            break;
        }
        payload_start += CORR_ALIGN*16;
    }

    const std::string tmp_path = out_path + ".tmp";
    FILE * f = llama_moe_os_fopen_utf8(tmp_path.c_str(), "wb");
    if (!f) {
        err = format("cannot write '%s': %s", tmp_path.c_str(), strerror(errno));
        return false;
    }

    sha256_t hs;
    sha256_init(&hs);
    sha256_update(&hs, (const unsigned char *) js.data(), js.size());
    unsigned char hdig[SHA256_DIGEST_SIZE];
    sha256_final(&hs, hdig);

    bool ok = true;
    const char magic[8] = { 'T', 'W', 'C', 'O', 'R', 'R', '0', '1' };
    const uint64_t jl = js.size();
    ok = ok && fwrite(magic, 1, 8, f) == 8;
    const uint64_t pre[3] = { jl, payload_start, fsize };
    ok = ok && fwrite(pre, 8, 3, f) == 3;
    ok = ok && fwrite(hdig, 1, 32, f) == 32;
    ok = ok && fwrite(js.data(), 1, jl, f) == jl;
    std::vector<unsigned char> pad(payload_start - 64 - jl, 0);
    ok = ok && (pad.empty() || fwrite(pad.data(), 1, pad.size(), f) == pad.size());
    for (const pair_fit * p : keys) {
        ok = ok && fwrite(p->Bt.data(), 1, nb, f) == nb;
    }
    if (fclose(f) != 0) {
        ok = false;
    }
    if (!ok) {
        err = format("writing '%s' failed", tmp_path.c_str());
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
#ifdef _WIN32
        std::remove(out_path.c_str());
        const int rc = std::rename(tmp_path.c_str(), out_path.c_str());
#else
        const int rc = -1;
#endif
        if (rc != 0) {
            err = format("cannot move the built file onto '%s': %s", out_path.c_str(), strerror(errno));
            std::remove(tmp_path.c_str());
            return false;
        }
    }
    return true;
}

// ---- enable -----------------------------------------------------------------------------------------------

bool llama_moe_corr_builder::poll_enable() {
    if (enable_ready.exchange(false)) {
        if (enable_fn) {
            enable_fn();
        }
        enabled.store(true);
        return true;
    }
    return false;
}

void llama_moe_corr_builder::stop_worker() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop.store(true);
    }
    cv_work.notify_all();
    if (worker.joinable()) {
        worker.join();
    }
}

llama_moe_corr_builder::~llama_moe_corr_builder() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop.store(true);
    }
    cv_work.notify_all();
    if (worker.joinable()) {
        worker.join();
    }
}