// Native five-tap feature capture and token-replay helper for Muse-Glimmer-1.5-30B.
// Targets upstream llama.cpp commit 43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100 (llama_batch_ext / llama_process).
// Captures GGUF pre-block input taps {2, 14, 26, 38, 50} (corresponding to HF target_layer_ids {1, 13, 25, 37, 49} + 1).
// Strictly refuses IQ3/IQ2/IQ1/GSQ-RCO development targets for training/replay/calibration.
#include "llama.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

void llama_set_embeddings_layer_inp(llama_context *, uint32_t, bool);
float * llama_get_embeddings_layer_inp(llama_context *, uint32_t);

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr int GLIMMER_HIDDEN = 6656;
static constexpr int GLIMMER_LAYERS = 52;
static const std::vector<int> GLIMMER_GGUF_TAPS = {2, 14, 26, 38, 50};

static void require(bool okay, const char * text) {
    if (!okay) throw std::runtime_error(text);
}

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

static bool is_forbidden_lowbit_label(const std::string & text) {
    const std::string low = to_lower(text);
    return low.find("iq3") != std::string::npos ||
           low.find("iq2") != std::string::npos ||
           low.find("iq1") != std::string::npos ||
           low.find("gsq-rco") != std::string::npos ||
           low.find("gsq_rco") != std::string::npos;
}

static bool finite(const float * values, size_t size) {
    return std::all_of(values, values + size, [](float value) { return std::isfinite(value); });
}

static void write_features(std::ofstream & file, const float * values, size_t size, bool half) {
    require(values != nullptr, "missing Glimmer five-tap feature pointer");
    require(finite(values, size), "nonfinite feature activation");
    if (half) {
        std::vector<ggml_fp16_t> rounded(size);
        ggml_fp32_to_fp16_row(values, rounded.data(), size);
        require(std::all_of(rounded.begin(), rounded.end(),
                            [](ggml_fp16_t v) { return std::isfinite(ggml_fp16_to_fp32(v)); }),
                "FP16 feature overflow");
        file.write(reinterpret_cast<const char *>(rounded.data()), size * 2);
    } else {
        file.write(reinterpret_cast<const char *>(values), size * 4);
    }
    require(bool(file), "feature write failed");
}

static void top_k(const float * row, int vocabulary, int soft, int peak_id,
                  std::vector<int32_t> & order, int32_t * ids, float * logprobs) {
    const float peak = row[peak_id];
    double total = 0.0;
    for (int v = 0; v < vocabulary; ++v) total += std::exp(double(row[v] - peak));
    const float normalizer = peak + float(std::log(total));
    order.resize(vocabulary);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + soft, order.end(), [row](int32_t a, int32_t b) {
        return row[a] > row[b] || (row[a] == row[b] && a < b);
    });
    for (int k = 0; k < soft; ++k) {
        ids[k] = order[k];
        logprobs[k] = row[order[k]] - normalizer;
    }
}

static void write_soft(std::ofstream & file, const float * row, int vocabulary, int soft, int peak_id) {
    std::vector<int32_t> order, ids(soft);
    std::vector<float> logprobs(soft);
    top_k(row, vocabulary, soft, peak_id, order, ids.data(), logprobs.data());
    file.write(reinterpret_cast<const char *>(ids.data()), sizeof(int32_t) * soft);
    file.write(reinterpret_cast<const char *>(logprobs.data()), sizeof(float) * soft);
}

int main(int argc, char ** argv) {
    try {
        const bool screen = argc == 4 && std::string(argv[3]) == "screen";
        const bool short_cli = argc == 3 || screen || (argc == 4 && std::string(argv[3]) == "replay");
        require(short_cli, "glimmer_capture TARGET CONTEXT [replay|screen]; requests on stdin");
        const bool replay_mode = argc == 4 && std::string(argv[3]) == "replay";
        const std::string target_path(argv[1]);
        require(!is_forbidden_lowbit_label(fs::path(target_path).filename().string()),
                "refusing IQ3/IQ2/IQ1/GSQ-RCO target for training/replay/calibration");

        const char * consistent = std::getenv("GGML_CUDA_DECODE_CONSISTENT");
        const int consistent_val = consistent ? std::atoi(consistent) : 0;
        const char * allow_unpatched = std::getenv("GLIMMER_ALLOW_UNPATCHED_CONSISTENCY");
        if (!allow_unpatched || std::string(allow_unpatched) != "1") {
            require(consistent_val == 32,
                    "GGML_CUDA_DECODE_CONSISTENT=32 required (or set GLIMMER_ALLOW_UNPATCHED_CONSISTENCY=1 explicitly for upstream control)");
        }

        llama_backend_init();
        auto cuda = ggml_backend_reg_by_name("CUDA");
        auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        require(cuda && gpu && ggml_backend_dev_backend_reg(gpu) == cuda,
                "GPU CUDA backend required; CPU fallback prohibited for native Glimmer capture");

        auto mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.n_gpu_layers = -1;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(target_path.c_str(), mp), llama_model_free);
        require(bool(model), "Glimmer model load failed");

        const char * ftype_name = llama_ftype_name(llama_model_ftype(model.get()));
        require(ftype_name != nullptr && !is_forbidden_lowbit_label(ftype_name),
                "refusing IQ3/IQ2/IQ1 GGUF ftype for training/replay/calibration");

        char architecture[128] = {};
        char general_name[256] = {};
        llama_model_meta_val_str(model.get(), "general.architecture", architecture, sizeof(architecture));
        llama_model_meta_val_str(model.get(), "general.name", general_name, sizeof(general_name));
        require(!is_forbidden_lowbit_label(general_name),
                "refusing IQ3/IQ2/IQ1/GSQ-RCO general.name for training/replay/calibration");
        require(std::string(architecture) == "muse-glimmer" &&
                        llama_model_n_embd(model.get()) == GLIMMER_HIDDEN &&
                        llama_model_n_layer(model.get()) == GLIMMER_LAYERS,
                "only qualified Muse-Glimmer-1.5-30B geometry (muse-glimmer, hidden=6656, layers=52) supported");

        const int context = std::stoi(argv[2]);
        require(context >= 1024 && context <= 32768, "context outside qualified bounds [1024, 32768]");

        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        const int batch_size = screen ? 64 : 512;
        cp.n_batch = batch_size;
        cp.n_ubatch = batch_size;
        cp.n_seq_max = 1;
        const int outputs = replay_mode ? 512 : 1;
        cp.n_outputs_max = outputs;
        cp.n_outputs_max_per_seq = outputs;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.offload_kqv = true;
        cp.op_offload = true;
        cp.swa_full = !screen;
        cp.type_k = screen ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
        cp.type_v = screen ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        cp.embeddings = false;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
        require(bool(ctx) && int(llama_n_ctx(ctx.get())) == context, "context creation mismatch");

        for (int tap : GLIMMER_GGUF_TAPS) {
            llama_set_embeddings_layer_inp(ctx.get(), uint32_t(tap), true);
        }

        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
                llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        require(bool(batch), "llama_batch_ext_init failed");

        auto vocab = llama_model_get_vocab(model.get());
        const int vocabulary = llama_vocab_n_tokens(vocab);
        std::vector<int> eog;
        for (int token = 0; token < vocabulary; ++token) {
            if (llama_vocab_is_eog(vocab, token)) eog.push_back(token);
        }
        std::cout << json({{"ready", true},
                           {"architecture", "muse-glimmer"},
                           {"ftype", ftype_name},
                           {"taps", GLIMMER_GGUF_TAPS},
                           {"gpu", ggml_backend_dev_description(gpu)}})
                             .dump()
                  << std::endl;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            require(line.size() <= 2 * 1024 * 1024, "capture request exceeds 2 MiB");
            const auto request = json::parse(line);
            if (request.contains("taps")) {
                const auto req_taps = request.at("taps").get<std::vector<int>>();
                require(req_taps == GLIMMER_GGUF_TAPS,
                        "request taps disagree with Glimmer GGUF pre-block taps {2, 14, 26, 38, 50}");
            }
            std::vector<llama_token> inputs = request.at("tokens").get<std::vector<llama_token>>();
            const int prompt = int(inputs.size());
            const int cap = request.at("output_cap").get<int>();
            const fs::path output = request.at("output").get<std::string>();
            const std::string dtype = request.at("feature_dtype").get<std::string>();
            const bool half = dtype == "float16";
            require(half || dtype == "float32", "unsupported feature dtype");

            std::vector<std::pair<int, int>> spans;
            if (request.contains("spans")) {
                spans = request.at("spans").get<std::vector<std::pair<int, int>>>();
            }
            const bool replay = request.contains("replay");
            const int chunk = replay ? request.at("replay").at("chunk").get<int>() : 1;
            const int soft = replay && request.at("replay").contains("soft")
                                     ? request.at("replay").at("soft").get<int>()
                                     : 0;
            require(soft >= 0 && soft <= 64 && soft < vocabulary, "soft targets take 0 to 64 entries");
            require(!replay || (replay_mode && !spans.empty() && chunk >= 1 && chunk <= outputs),
                    "token replay requires replay mode, spans and a chunk of 1 to 512");
            int previous = -1;
            for (auto [first, last] : spans) {
                require(previous < first && first <= last && (replay ? last < prompt : last + 1 < prompt),
                        "invalid supervised span");
                previous = last;
            }
            require(prompt > 0 && (spans.empty() ? cap > 0 : cap == 0) && cap <= 4096 && prompt + cap <= context,
                    "capture request exceeds context");
            for (int token : inputs) require(token >= 0 && token < vocabulary, "invalid input token");
            require(!fs::exists(output) && fs::is_directory(output.parent_path()), "new output directory required");

            const uint64_t bound = uint64_t(prompt + cap) * GLIMMER_HIDDEN * GLIMMER_GGUF_TAPS.size() * (half ? 2 : 4);
            require(fs::space(output.parent_path()).available > bound + 1024 * 1024 * 1024ULL,
                    "insufficient capture disk space");
            require(fs::create_directory(output), "cannot create capture output");

            llama_memory_clear(llama_get_memory(ctx.get()), true);
            std::vector<std::ofstream> files;
            for (int tap : GLIMMER_GGUF_TAPS) {
                files.emplace_back(output / ("layer-" + std::to_string(tap) + (half ? ".f16" : ".f32")),
                                   std::ios::binary);
                require(bool(files.back()), "cannot create tap feature file");
            }
            std::ofstream soft_file;
            if (soft > 0) {
                soft_file.open(output / "soft.bin", std::ios::binary);
                require(bool(soft_file), "cannot create soft target file");
            }

            std::vector<int> positions, labels, generated;
            int next = -1;
            std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(nullptr, llama_sampler_free);
            const auto sampling = request.value("sampling", json(nullptr));
            if (!sampling.is_null()) {
                require(screen && spans.empty(), "sampling requires screen generation");
                const float temp = sampling.at("temperature");
                const float p = sampling.at("top_p");
                const int64_t seed = sampling.at("seed");
                require(temp > 0 && p > 0 && p <= 1 && seed >= 0 && seed < UINT32_MAX, "invalid sampling");
                sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temp));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(p, 1));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(uint32_t(seed)));
            }

            auto decode_batch = [&](int start, int count, bool all_logits, bool last_logit) {
                llama_batch_ext_clear(batch.get());
                for (int i = 0; i < count; ++i) {
                    const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, inputs.at(size_t(start + i)));
                    require(idx >= 0, "llama_batch_ext_add_token failed");
                    const llama_pos p = start + i;
                    require(llama_batch_ext_set_pos(batch.get(), idx, &p), "llama_batch_ext_set_pos failed");
                    if (all_logits || (last_logit && i == count - 1)) {
                        require(llama_batch_ext_set_output_logits(batch.get(), idx, true),
                                "llama_batch_ext_set_output_logits failed");
                    }
                }
                const int32_t status = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
                require(status == 0, "native llama_process failed");
                llama_synchronize(ctx.get());
                for (size_t t = 0; t < GLIMMER_GGUF_TAPS.size(); ++t) {
                    write_features(files[t],
                                   llama_get_embeddings_layer_inp(ctx.get(), uint32_t(GLIMMER_GGUF_TAPS[t])),
                                   size_t(count) * GLIMMER_HIDDEN, half);
                }
            };

            auto consume = [&](int start, int count, bool prediction) {
                decode_batch(start, count, false, prediction);
                if (prediction) {
                    const float * logits = llama_get_logits_ith(ctx.get(), count - 1);
                    require(logits != nullptr && finite(logits, size_t(vocabulary)), "invalid target logits");
                    next = int(std::max_element(logits, logits + vocabulary) - logits);
                    positions.push_back(start + count - 1);
                    labels.push_back(next);
                    if (soft > 0) write_soft(soft_file, logits, vocabulary, soft, next);
                    if (sampler) next = llama_sampler_sample(sampler.get(), ctx.get(), count - 1);
                }
            };

            auto replay_chunk = [&](int start, int count) {
                decode_batch(start, count, true, false);
                std::vector<const float *> rows(static_cast<size_t>(count));
                for (int i = 0; i < count; ++i) {
                    rows[size_t(i)] = llama_get_logits_ith(ctx.get(), i);
                    require(rows[size_t(i)] != nullptr, "missing replay logits");
                }
                std::vector<int> chosen(static_cast<size_t>(count));
                std::vector<char> valid(static_cast<size_t>(count));
                std::vector<int32_t> top_ids(size_t(count) * size_t(soft));
                std::vector<float> top_logprobs(size_t(count) * size_t(soft));
                const int workers = std::max(
                        1, std::min(count, int(std::min(8u, std::thread::hardware_concurrency()))));
                std::vector<std::thread> pool;
                for (int w = 0; w < workers; ++w) {
                    pool.emplace_back([&, w] {
                        std::vector<int32_t> order;
                        for (int i = w; i < count; i += workers) {
                            valid[size_t(i)] = finite(rows[size_t(i)], size_t(vocabulary));
                            chosen[size_t(i)] = int(std::max_element(rows[size_t(i)], rows[size_t(i)] + vocabulary) - rows[size_t(i)]);
                            if (soft > 0 && valid[size_t(i)]) {
                                top_k(rows[size_t(i)], vocabulary, soft, chosen[size_t(i)], order,
                                      &top_ids[size_t(i) * size_t(soft)], &top_logprobs[size_t(i) * size_t(soft)]);
                            }
                        }
                    });
                }
                for (auto & worker : pool) worker.join();
                for (int i = 0; i < count; ++i) {
                    require(valid[size_t(i)], "nonfinite replay logits");
                    next = chosen[size_t(i)];
                    positions.push_back(start + i);
                    labels.push_back(next);
                    if (soft > 0) {
                        soft_file.write(reinterpret_cast<const char *>(&top_ids[size_t(i) * size_t(soft)]),
                                        sizeof(int32_t) * size_t(soft));
                        soft_file.write(reinterpret_cast<const char *>(&top_logprobs[size_t(i) * size_t(soft)]),
                                        sizeof(float) * size_t(soft));
                    }
                }
            };

            auto prefill = [&](int from, int to, bool prediction) {
                for (int start = from; start < to; start += batch_size) {
                    consume(start, std::min(batch_size, to - start), prediction && start + batch_size >= to);
                }
            };

            if (screen && spans.empty()) {
                const int first = std::max(0, prompt - batch_size);
                const int last = std::max(0, prompt - 4);
                prefill(0, first, false);
                prefill(first, last, false);
                prefill(last, prompt, true);
            } else if (spans.empty()) {
                prefill(0, prompt, true);
            }
            int position = 0;
            for (auto [first, last] : spans) {
                prefill(position, first + 1, true);
                if (replay) {
                    for (int token = first + 1; token <= last; token += chunk) {
                        replay_chunk(token, std::min(chunk, last + 1 - token));
                    }
                } else {
                    for (int token = first + 1; token <= last; ++token) consume(token, 1, true);
                }
                position = last + 1;
            }
            if (!spans.empty()) prefill(position, prompt, false);
            while (spans.empty() && int(generated.size()) < cap && !llama_vocab_is_eog(vocab, next)) {
                generated.push_back(next);
                inputs.push_back(next);
                consume(int(inputs.size()) - 1, 1, true);
            }
            for (auto & file : files) {
                file.close();
                require(bool(file), "feature close failed");
            }
            if (soft > 0) {
                soft_file.close();
                require(bool(soft_file), "soft target close failed");
            }
            const bool stopped = llama_vocab_is_eog(vocab, next);
            json metadata = {
                    {"schema", 2},
                    {"status", "native_capture_complete"},
                    {"architecture", "muse-glimmer"},
                    {"ftype", ftype_name},
                    {"feature_dtype", dtype},
                    {"feature_semantics", "zero_based_pre_block_input_all_tokens"},
                    {"feature_shape", {inputs.size(), GLIMMER_HIDDEN}},
                    {"taps", GLIMMER_GGUF_TAPS},
                    {"hf_target_layer_ids", {1, 13, 25, 37, 49}},
                    {"input_tokens", inputs},
                    {"prompt_tokens", spans.empty() ? prompt : spans[0].first + 1},
                    {"greedy_ids", labels},
                    {"logit_positions", positions},
                    {"eog_ids", eog},
                    {"generated_tokens", generated},
                    {"stop_type", !spans.empty() ? "spans" : stopped ? "eos" : "limit"},
                    {"output_cap", cap},
                    {"settings",
                     {{"context", context},
                      {"batch", batch_size},
                      {"ubatch", batch_size},
                      {"kv", screen ? "Q4_0" : "F16"},
                      {"swa_full", !screen},
                      {"flash_attention", "on"},
                      {"consistent", consistent_val},
                      {"sampling", "raw_argmax_lowest_id_tie"}}}};
            if (screen) {
                metadata["settings"]["prefill"] = "server-checkpoints-64-4";
                if (sampler) metadata["settings"]["sampling"] = sampling;
                metadata["next_id"] = next;
                std::string text(generated.size() * 32 + 1024, ' ');
                auto decode = [&] {
                    return llama_detokenize(vocab, generated.data(), generated.size(), text.data(), text.size(), false, true);
                };
                int n = generated.empty() ? 0 : decode();
                if (n < 0) {
                    text.resize(-n);
                    n = decode();
                }
                require(n >= 0, "detokenization failed");
                text.resize(n);
                metadata["text"] = text;
            }
            if (!spans.empty()) metadata["supervised_spans"] = spans;
            if (replay) metadata["replay"] = {{"route", "token-replay-v1"}, {"chunk", chunk}, {"outputs", outputs}};
            if (soft > 0) {
                metadata["soft_targets"] = {
                        {"file", "soft.bin"},
                        {"k", soft},
                        {"positions", labels.size()},
                        {"layout", "per logit position: k int32 token ids, then k float32 log-probabilities, descending"}};
            }
            std::ofstream meta(output / "capture.json");
            meta << metadata.dump(2, ' ', false, json::error_handler_t::replace) << '\n';
            meta.close();
            require(bool(meta), "capture metadata write failed");
            std::cout << json({{"status", "complete"},
                               {"output", output.string()},
                               {"input_tokens", prompt},
                               {"generated_tokens", generated.size()},
                               {"stop_type", metadata["stop_type"]}})
                                 .dump()
                      << std::endl;
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "glimmer_capture refused: " << error.what() << std::endl;
        return 1;
    }
}
