#pragma once

// The trained correction of the router-trick guess, in the engine.
// The file (the format is in tokenwing-tools/correction/correction_file.py) holds, per (target layer X, lead d), a matrix Bt [n_expert, n_embd]. At model load, for every pair
// this run's guesses can use, this builds
//     W'(X, d) = W_X * g_X[None, :] + Bt          (when X has ffn_norm; one tensor on the buffer type of X's router, plus a tensor of ones on X's ffn_norm buffer type)
//     W'(X, d) = W_X + Bt                         (on a hyper-connection model with hc_ffn_norm and no ffn_norm, applied to the model's own guess input for X)
// On a model with ffn_norm, the guess for (X, d) is W' . rms_norm(base) with the ones replacing the gain; on a hyper-connection model it is W' . guess_in(X).
// --moe-stream-corr-q8 1 keeps the folded W' tensors as Q8_0 instead of F32 (a quarter of the bytes; the guess matvec reads them with an F32 activation,
// the supported combination). Guess-only: the folded matrix scores candidates for prefetching, the real routing of every layer stays the model's own F32 router.
// A pair absent from the file, or any refusal, keeps the plain guess. Nothing here changes the real routing of any layer.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct llama_model;
struct llama_moe_stream;
struct llama_moe_stream_layer;
struct llama_moe_stream_wave;

// The memory plan's view (the load-time weight walk and --moe-stream-plan-only): the bytes the file's tensors would take, per TARGET layer (the matrices of its pairs
// plus the ones tensor), for a run whose settings let the guess use them. Reads the header only (no payload). An upper bound: a pair is counted when its target is a
// MoE layer and its lead is within the lookahead, whether or not the engine ends up streaming that layer. Empty = nothing would be loaded (no file, another model,
// unreadable header). The caller applies the settings the load refuses for (pred-shared 0, prefetch 0, the chance table, prefetch lead 2).
struct llama_moe_correction_plan_in {
    std::string path;
    uint64_t    base = 0, size = 0;   // the correction file is the `size` bytes at `base` of `path` (appended to a model file); 0 = the whole file
    std::string arch;
    int64_t     n_embd = 0, n_expert = 0;
    uint32_t    n_layer_all = 0, n_layer_dense = 0, n_layer_nextn = 0;
    int32_t     lookahead = 1;
    int32_t     corr_q8 = 0;    // --moe-stream-corr-q8: the W' tensors would be Q8_0, not F32 (only when n_embd % 32 == 0)
};
std::vector<std::pair<int32_t, int64_t>> llama_moe_correction_plan(const llama_moe_correction_plan_in & in);

struct llama_moe_correction {
    llama_moe_correction() = default;
    llama_moe_correction(const llama_moe_correction &) = delete;
    llama_moe_correction & operator=(const llama_moe_correction &) = delete;
    ~llama_moe_correction() { clear(); }

    bool on() const { return !w.empty(); }

    // the corrected router matrix of the guess for layer `target`, `lead` layers ahead (nullptr = the plain guess)
    ggml_tensor * gate(int32_t target, int32_t lead) const {
        const auto it = w.find({ target, lead });
        return it == w.end() ? nullptr : it->second;
    }
    // the ones that replace the target's ffn_norm gain in that guess (nullptr = no corrected pair for this target)
    ggml_tensor * unit(int32_t target) const {
        const auto it = unit_of.find(target);
        return it == unit_of.end() ? nullptr : it->second;
    }

    // Reads the file and builds the tensors. Never throws on a refusal: it prints one line ("NOT used (the plain guess runs): <why>") and
    // leaves everything as it was. Must run after the model's tensors are loaded and before the combined-guess stacks are built.
    // `base` / `size`: the file is the `size` bytes at `base` of `path` (data appended to the model file), size 0 = the whole file
    void load(const llama_model & model, const llama_moe_stream & ms, const std::string & path, uint64_t base = 0, uint64_t size = 0);

    size_t bytes() const { return n_bytes; }

private:
    std::map<std::pair<int32_t, int32_t>, ggml_tensor *> w;
    std::map<int32_t, ggml_tensor *>                     unit_of;
    std::vector<ggml_context *>                          ctxs;
    std::vector<ggml_backend_buffer_t>                   bufs;
    size_t                                               n_bytes = 0;

    void clear();
};

// ---- the correction builder --------------------------------------------------------------------------------
// (llama-moe-corr-build.cpp: the maths and the file writing; llama_moe_stream owns one when --moe-stream-correction
// resolves to nothing for a streamable plain GGUF, or when the value is the word `auto`)

struct llama_moe_stream;

struct llama_moe_corr_builder {
    llama_moe_corr_builder(llama_moe_stream & ms, const llama_model & model, std::string out_path, int64_t words);
    ~llama_moe_corr_builder();

    bool start();                 // allocates the rows and the ring, launches the worker; false with one line (nothing to fit)
    bool poll_enable();           // main thread, between calls: true when the built file was loaded and is now in use
    void stop_worker();           // joins the worker (the destructor does it)

    std::function<void()> enable_fn;   // set by the model: loads the written file into the live run

    struct xslot;
    struct pair_fit;
    struct block;

    void word(const llama_moe_stream_layer * sl, const llama_moe_stream_wave * w, int64_t n_tok);

private:
    void run();
    void transpose_block(block & b, int64_t at);
    void solve();
    bool write_file(std::string & err);

    llama_moe_stream * ms;
    const llama_model * model;
    std::string out_path;
    size_t words_target = 6144;

    int64_t n_embd = 0, n_expert = 0;
    bool hc_norm = true;
    int32_t lead_cap = 1;
    int64_t rows_cap = 0;

    std::vector<xslot> xs;
    std::vector<pair_fit> pairs;
    std::vector<float> gain;         // non-hc models: the x0 = vec / g_{L+1} rows, read once

    std::vector<float>   X;          // [xslot][rows_cap][n_embd]
    std::vector<float>   Dl;         // [pair][rows_cap][n_expert]
    std::vector<uint8_t> valid;      // [pair][rows_cap]: the pair made a guess at that word

    std::vector<block> ring;
    std::deque<block *> free_blocks;
    std::deque<block *> ready_blocks;
    block * cur_blk = nullptr;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::thread worker;

    std::atomic<int64_t> nsamp{ 0 };
    std::atomic<bool> started{ false }, stop{ false }, sampling_closed{ false }, done_flag{ false }, enable_ready{ false };
    std::atomic<bool> enabled{ false };
    int32_t last_il = -1;
    size_t n_written = 0;
    int64_t n_ring_dropped = 0;
};

// the RAM the builder holds during calibration (counted into --moe-stream-ram's non-pool memory)
size_t llama_moe_corr_build_bytes(int64_t n_moe_streamed, int64_t n_embd, int64_t n_expert, int32_t lead_max, int64_t words);
