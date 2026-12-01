#include "testing.h"

#include "mtmd-audio.h"
#include "mtmd-image.h"
#include "mtmd-internal.h"
#include "clip.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// this test file contains:
// 1. test cases for mtmd helpers
// 2. test cases for internal mtmd components
// internal headers can be included here

struct test_registry {
    using fn_t = void (*)(testing &);

    struct entry {
        std::string name;
        fn_t fn;
    };

    static std::vector<entry> & all() {
        static std::vector<entry> entries;
        return entries;
    }

    test_registry(const char * name, fn_t fn) {
        all().push_back({ name, fn });
    }
};

#define MAKE_TEST(name)                                               \
    static void name(testing & t);                                    \
    static const test_registry test_registry_ ## name(#name, &name);  \
    static void name(testing & t)


//
// mtmd_image
//

MAKE_TEST(test_image_preprocessor_dyn_size) {
    // { patch_size, image size, expected size }
    // a side that is an even number plus .5 merged patches rounds down, like Python round() in smart_resize
    const std::vector<std::tuple<int, clip_image_size, clip_image_size>> cases = {
        { 16, {  768, 400 }, {  768, 384 } },
        { 16, {  800, 336 }, {  800, 320 } },
        { 16, {  400, 400 }, {  384, 384 } },
        { 16, {  640, 240 }, {  640, 256 } },
        { 14, {  966, 560 }, {  952, 560 } },
    };

    for (const auto & [patch_size, input, expected] : cases) {
        clip_hparams hparams;
        hparams.patch_size = patch_size;
        hparams.n_merge = 2;
        hparams.image_round_half_even = true;
        hparams.set_limit_image_tokens(8, 4096);

        const clip_image_size actual = mtmd_image_preprocessor_dyn_size::get_target_size(hparams, input);
        const std::string name = std::to_string(input.width) + "x" + std::to_string(input.height);
        t.assert_equal(name + " width", expected.width, actual.width);
        t.assert_equal(name + " height", expected.height, actual.height);
    }
}

MAKE_TEST(test_image_preprocessor_dyn_size_max_tokens_override) {
    clip_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2; // align = 32 px (Qwen3-VL)
    hparams.image_round_half_even = true;
    hparams.set_limit_image_tokens(8, 4096);

    const clip_image_size src = { 2560, 1440 }; // 3.68 MP (3600 tokens @ 32x32)

    // Default (-1): fits within 4096 tokens, preserves full 2560x1440 (both multiples of 32)
    const clip_image_size sz_default = mtmd_image_preprocessor_dyn_size::get_target_size(hparams, src, -1);
    t.assert_equal("default width",  2560, sz_default.width);
    t.assert_equal("default height", 1440, sz_default.height);

    // detail="low" -> max_tokens_override = 512: downscales cleanly while aligned to 32
    const clip_image_size sz_low = mtmd_image_preprocessor_dyn_size::get_target_size(hparams, src, 512);
    t.assert_equal("low align w", 0, sz_low.width % 32);
    t.assert_equal("low align h", 0, sz_low.height % 32);
    const int low_tokens = (sz_low.width / 32) * (sz_low.height / 32);
    t.assert_true("low tokens <= 512", low_tokens > 0 && low_tokens <= 512);
    t.assert_true("low smaller than default", low_tokens < (sz_default.width / 32) * (sz_default.height / 32));

    // Override higher than model image_max_tokens still clamps to model ceiling (4096)
    const clip_image_size huge = { 4096, 4096 };
    const clip_image_size sz_clamped = mtmd_image_preprocessor_dyn_size::get_target_size(hparams, huge, 99999);
    const int clamped_tokens = (sz_clamped.width / 32) * (sz_clamped.height / 32);
    t.assert_true("clamped <= 4096", clamped_tokens > 0 && clamped_tokens <= 4096);

    // min_tokens higher than override must not trigger min_pixels > max_pixels
    hparams.set_limit_image_tokens(1024, 4096);
    const clip_image_size sz_min_clamped = mtmd_image_preprocessor_dyn_size::get_target_size(hparams, src, 256);
    const int min_clamped_tokens = (sz_min_clamped.width / 32) * (sz_min_clamped.height / 32);
    t.assert_true("min-clamped <= 256", min_clamped_tokens > 0 && min_clamped_tokens <= 256);
}

MAKE_TEST(test_image_preprocessor_lfm2) {
    clip_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.set_limit_image_tokens(64, 256);

    // { image size, expected tiling }
    const std::vector<std::pair<clip_image_size, bool>> cases = {
        { {  704, 704 }, false },
        // 720 / (patch_size * n_merge) is exactly 22.5, so this only matches HF
        // if round_by_factor rounds half to even (22) instead of away from zero (23)
        { {  720, 720 }, false },
        { {  736, 736 }, true  },
        { { 1024, 977 }, true  },
        { { 1056, 384 }, false },
    };

    for (const auto & [size, expected] : cases) {
        const bool actual = mtmd_image_preprocessor_lfm2::should_tile(hparams, size);

        t.assert_equal(
            "tiling for " + std::to_string(size.width) + "x" + std::to_string(size.height),
            std::string(expected ? "tiled" : "single"),
            std::string(actual   ? "tiled" : "single"));
    }
}

//
// mtmd temporal merge
//

MAKE_TEST(test_temporal_merge_grouping) {
    std::vector<mtmd::bitmap_ptr> pool; // keeps the bitmaps alive until the end of the test

    // spec chars:
    //   v = video frame, w = video frame of another size, a = audio, i = plain image, t = text
    auto make_parts = [&pool](const std::string & spec) {
        std::vector<mtmd_internal_part> parts;
        for (char c : spec) {
            if (c == 't') {
                parts.push_back({ "hello", nullptr });
                continue;
            }
            mtmd_bitmap * bm = nullptr;
            switch (c) {
                case 'v': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                case 'w': bm = mtmd_bitmap_init(200, 200, nullptr);   break;
                case 'a': bm = mtmd_bitmap_init_from_audio(100, nullptr); break;
                case 'i': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                default: throw std::runtime_error(std::string("unknown spec char: ") + c);
            }
            mtmd_bitmap_set_mergeable(bm, c != 'i');
            pool.emplace_back(bm);
            parts.push_back({ "", bm });
        }
        return parts;
    };

    // { parts, n_merge, expected size of each group }
    const std::vector<std::tuple<std::string, int, std::string>> cases = {
        { "vv",   2, "2"    },
        { "vvv",  2, "21"   },
        { "vvvv", 2, "22"   },
        { "vvi",  2, "21"   },
        { "tvvt", 2, "2"    },
        { "vtv",  2, "11"   }, // text in between breaks the merge
        { "vw",   2, "11"   }, // different sizes cannot be merged
        { "aa",   2, "11"   }, // audio is never merged
        { "ii",   2, "11"   }, // two unrelated images must stay separated
        { "iv",   2, "11"   },
        { "vi",   2, "11"   },
        { "vv",   1, "11"   }, // model without temporal merge
    };

    for (const auto & [spec, n_merge, expected] : cases) {
        auto parts  = make_parts(spec);
        auto groups = mtmd_group_mergeable_bitmaps(parts, n_merge);

        std::string actual;
        for (const auto & group : groups) {
            actual += std::to_string(group.size());
        }

        const std::string name = "\"" + spec + "\" with n_merge=" + std::to_string(n_merge);
        t.assert_equal("groups for " + name, expected, actual);

        size_t n_bitmap_parts = 0;
        for (const auto & p : parts) {
            n_bitmap_parts += p.bitmap != nullptr ? 1 : 0;
        }
        t.assert_equal("remaining bitmap parts for " + name, groups.size(), n_bitmap_parts);
    }
}

//
// mtmd_audio
//

MAKE_TEST(test_audio_preprocessor_conformer) {
    clip_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 512;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    // 0.4 s of tones, 0.2 s of silence, 0.4 s of a quiet tone
    const double pi = 3.14159265358979323846;
    const int sr = hparams.audio_sample_rate;
    std::vector<float> samples(sr, 0.0f);
    for (int i = 0; i < sr; i++) {
        const double ts = (double) i / sr;
        if (i < 0.4 * sr) {
            samples[i] = (float) (0.3 * std::sin(2 * pi * 300 * ts) + 0.2 * std::sin(2 * pi * 1200 * ts) + 0.1 * std::sin(2 * pi * 3500 * ts));
        } else if (i >= 0.6 * sr) {
            samples[i] = (float) (1e-3 * std::sin(2 * pi * 800 * ts));
        }
    }

    mtmd_audio_preprocessor_conformer preproc(hparams);
    preproc.initialize();
    std::vector<mtmd_audio_mel> mels;
    if (!t.assert_true("preprocess", preproc.preprocess(samples.data(), samples.size(), mels))) {
        return;
    }
    const mtmd_audio_mel & mel = mels[0];
    t.assert_equal("n_len", (int64_t) 101, mel.n_len);

    // reference values from NeMo AudioToMelSpectrogramPreprocessor (liquid-audio 1.3.0)
    // { mel bin, frame, value }
    const std::vector<std::tuple<int, int, float>> cases = {
        {   8,  0,  3.6104f }, // tones
        {  24, 50, -0.6371f }, // silence
        {  24, 60, -0.0476f }, // silence -> quiet tone
        { 100, 20, -0.0913f }, // tones, high bin
    };
    for (const auto & [bin, frame, expected] : cases) {
        const float actual = mel.data[bin * mel.n_len + frame];
        t.assert_true("mel[" + std::to_string(bin) + "][" + std::to_string(frame) + "] = " + std::to_string(actual) + ", expected " + std::to_string(expected), std::fabs(actual - expected) < 1e-3f);
    }
}

//
// weights on demand (needs a real mmproj file: MTMD_TEST_MMPROJ=path; skipped without it)
//

MAKE_TEST(test_weights_on_demand) {
    const char * fname = std::getenv("MTMD_TEST_MMPROJ");
    if (fname == nullptr) {
        std::cout << "  skipped: set MTMD_TEST_MMPROJ to an mmproj file with a vision encoder\n";
        return;
    }
    // MTMD_TEST_MMPROJ_GPU=1: both on the first GPU, and the free memory checked after each free
    const bool on_gpu = std::getenv("MTMD_TEST_MMPROJ_GPU") != nullptr;
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; on_gpu && i < ggml_backend_dev_count() && gpu == nullptr; i++) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu = ggml_backend_dev_get(i);
        }
    }
    if (on_gpu && !t.assert_true("a GPU", gpu != nullptr)) {
        return;
    }
    const auto gpu_free = [&]() { size_t f = 0, tot = 0; if (gpu) { ggml_backend_dev_memory(gpu, &f, &tot); } return (int64_t) f; };
    clip_context_params params = {
        /* use_gpu           */ on_gpu,
        /* device            */ nullptr,
        /* flash_attn_type   */ CLIP_FLASH_ATTN_TYPE_AUTO,
        /* image_min_tokens  */ -1,
        /* image_max_tokens  */ 256, // keeps the CPU encodes below short
        /* warmup            */ true,
        /* cb_eval           */ nullptr,
        /* cb_eval_user_data */ nullptr,
        /* no_alloc          */ false,
        /* weights_on_demand */ false,
        /* progress_callback */ nullptr,
        /* progress_callback_user_data */ nullptr,
    };
    clip_ctx * full = clip_init(fname, params).ctx_v;
    params.weights_on_demand = true;
    clip_ctx * lazy = clip_init(fname, params).ctx_v;
    if (!t.assert_true("both contexts made", full != nullptr && lazy != nullptr)) {
        clip_free(full);
        clip_free(lazy);
        return;
    }
    t.assert_true("full: weights loaded", clip_weights_loaded(full));
    t.assert_true("lazy: no weights at init", !clip_weights_loaded(lazy));
    t.assert_equal("projector type", (int) clip_get_projector_type(full), (int) clip_get_projector_type(lazy));
    t.assert_equal("image max tokens", clip_get_image_max_tokens(full), clip_get_image_max_tokens(lazy));
    t.assert_equal("n_mmproj_embd", clip_n_mmproj_embd(full), clip_n_mmproj_embd(lazy));

    const auto make_image = [](int nx, int ny) {
        clip_image_u8 img;
        img.set_size({ nx, ny }, false);
        for (int y = 0; y < ny; y++) {
            for (int x = 0; x < nx; x++) {
                img.set_pixel(x, y, { (uint8_t) (x*7 + y), (uint8_t) (y*3), (uint8_t) ((x ^ y) & 0xff) });
            }
        }
        return img;
    };

    // the tokenizer's part: preprocessing and the token counts, from the hyperparameters alone
    const mtmd_image_preprocessor_dyn_size pre_full(full), pre_lazy(lazy);
    clip_image_f32_batch first;
    for (const auto & [nx, ny] : std::vector<std::pair<int, int>>{ { 640, 480 }, { 1280, 720 }, { 333, 777 }, { 64, 64 } }) {
        const clip_image_u8 img = make_image(nx, ny);
        const std::string name = std::to_string(nx) + "x" + std::to_string(ny);
        for (const int32_t cap : { -1, 64 }) {
            const mtmd_image_preproc_out a = pre_full.preprocess(img, cap);
            const mtmd_image_preproc_out b = pre_lazy.preprocess(img, cap);
            if (!t.assert_equal(name + " entries", a.entries.size(), b.entries.size())) {
                continue;
            }
            for (size_t i = 0; i < a.entries.size(); i++) {
                t.assert_equal(name + " nx",       a.entries[i].nx(), b.entries[i].nx());
                t.assert_equal(name + " ny",       a.entries[i].ny(), b.entries[i].ny());
                t.assert_equal(name + " n_tokens", clip_n_output_tokens(full, &a.entries[i]), clip_n_output_tokens(lazy, &b.entries[i]));
                t.assert_equal(name + " n_tokens_x", clip_n_output_tokens_x(full, &a.entries[i]), clip_n_output_tokens_x(lazy, &b.entries[i]));
                t.assert_equal(name + " n_tokens_y", clip_n_output_tokens_y(full, &a.entries[i]), clip_n_output_tokens_y(lazy, &b.entries[i]));
            }
            if (first.entries.empty() && cap == 64 && !a.entries.empty()) {
                first.entries.push_back(a.entries[0]);
            }
        }
    }

    // the encode: refused without the weights, the same embeddings once loaded, and again after a free and a second load
    if (!t.assert_true("an image to encode", !first.entries.empty())) {
        clip_free(full);
        clip_free(lazy);
        return;
    }
    const size_t n_out = (size_t) clip_n_output_tokens(full, &first.entries[0]) * (size_t) clip_n_mmproj_embd(full);
    std::vector<float> e_full(n_out, 0.0f), e_lazy(n_out, 0.0f);
    t.assert_true("full encode", clip_image_batch_encode(full, 4, &first, e_full));
    const int64_t free_before = gpu_free();
    t.assert_true("lazy encode refused without weights", !clip_image_batch_encode(lazy, 4, &first, e_lazy));
    for (int round = 0; round < 2; round++) {
        const std::string r = "round " + std::to_string(round) + ": ";
        if (!t.assert_true(r + "load", clip_load_weights(lazy, on_gpu))) {
            break;
        }
        t.assert_true(r + "loaded", clip_weights_loaded(lazy));
        std::fill(e_lazy.begin(), e_lazy.end(), 0.0f);
        t.assert_true(r + "lazy encode", clip_image_batch_encode(lazy, 4, &first, e_lazy));
        t.assert_equal(r + "embedding size", e_full.size(), e_lazy.size());
        float max_diff = e_full.size() == e_lazy.size() ? 0.0f : 1.0f;
        double sum_abs = 0.0;
        for (size_t i = 0; i < e_full.size() && i < e_lazy.size(); i++) {
            max_diff = std::max(max_diff, std::fabs(e_full[i] - e_lazy[i]));
            sum_abs += std::fabs(e_lazy[i]);
        }
        t.assert_true(r + "embeddings are not all zero", sum_abs > 0.0);
        t.assert_true(r + "same embeddings (max diff " + std::to_string(max_diff) + ")", max_diff == 0.0f);
        const int64_t free_loaded = gpu_free();
        clip_free_weights(lazy);
        t.assert_true(r + "freed", !clip_weights_loaded(lazy));
        if (on_gpu) {
            const int64_t free_after = gpu_free();
            std::cout << "  " << r << "free GPU memory " << free_before/1048576 << " MiB before the load, " << free_loaded/1048576
                      << " MiB loaded, " << free_after/1048576 << " MiB after the free\n";
            t.assert_true(r + "the GPU memory is back (within 64 MiB)", free_after >= free_before - (64LL << 20));
        }
    }

    clip_free(full);
    clip_free(lazy);
}

//
// main
//

int main(int argc, char ** argv) {
    testing t(std::cout);
    t.verbose = true;

    // usage: test-mtmd-impl [filter_regex]
    for (int i = 1; i < argc; i++) {
        t.set_filter(argv[i]);
    }

    for (const auto & e : test_registry::all()) {
        t.test(e.name, e.fn);
    }

    return t.summary();
}
