#include "llama.h"
#include "sampling.h"
#include "json.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

uint32_t float_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

uint64_t fnv1a_u32(uint64_t h, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        h ^= (v >> (8 * i)) & 0xffu;
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex_u64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

std::string hex_u32(uint32_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(8) << v;
    return oss.str();
}

struct top_p_case_spec {
    const char * name;
    std::vector<common_sampler_type> samplers;
    float top_p;
    float temp;
    int32_t min_keep;
    int32_t n_probs;
    int mode; // 0=normal_09, 1=wide_099, 2=wide_spill_099, 3=forced_tail, 4=forced_tail_mk512, 5=post_probs
};

void fill_top_p_logits(float * logits, int size, int mode) {
    std::mt19937 rng(4200 + mode);
    std::uniform_real_distribution<float> jitter(-0.002f, 0.002f);
    for (int i = 0; i < size; ++i) {
        if (mode == 0 || mode == 5) {
            if (i < 16) {
                logits[i] = 10.0f - 0.18f * float(i) + jitter(rng);
            } else if (i < 1500) {
                logits[i] = 4.0f - 0.003f * float(i - 16) + jitter(rng);
            } else {
                logits[i] = -14.0f - 0.00005f * float(i) + jitter(rng);
            }
        } else if (mode == 1) {
            if (i < 800) {
                logits[i] = 8.0f - 0.005f * float(i) + jitter(rng);
            } else if (i < 3000) {
                logits[i] = 1.0f - 0.0015f * float(i - 800) + jitter(rng);
            } else {
                logits[i] = -12.0f - 0.00005f * float(i) + jitter(rng);
            }
        } else if (mode == 2) {
            if (i < 5500) {
                logits[i] = 8.0f - 0.0018f * float(i) + jitter(rng);
            } else {
                logits[i] = -10.0f - 0.00005f * float(i) + jitter(rng);
            }
        } else if (mode == 3) {
            logits[i] = 2.0f - 0.00004f * float(i) + jitter(rng);
        } else {
            if (i < 6000) {
                logits[i] = 5.0f - 0.0015f * float(i) + jitter(rng);
            } else {
                logits[i] = -3.0f - 0.00003f * float(i) + jitter(rng);
            }
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 3 && argc != 4) throw std::runtime_error("usage: binary-verifier-test MODEL TRIALS");
        const int trials = std::stoi(argv[2]);
        if (trials < 10000 || trials > 100000) throw std::runtime_error("bounded trials required");
        llama_backend_init();
        auto model_params = llama_model_default_params();
        const std::string device = argc == 4 ? argv[3] : "cuda";
        if (device != "cpu" && device != "cuda") throw std::runtime_error("device must be cpu or cuda");
        model_params.n_gpu_layers = device == "cuda" ? 99 : 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], model_params), llama_model_free);
        if (!model) throw std::runtime_error("target model load failed");
        auto context_params = llama_context_default_params();
        context_params.n_ctx = 512;
        context_params.n_batch = 1;
        context_params.n_ubatch = 1;
        context_params.n_threads = 2;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), context_params), llama_free);
        if (!ctx) throw std::runtime_error("target context failed");
        llama_token input = 1;
        if (llama_decode(ctx.get(), llama_batch_get_one(&input, 1)) != 0) throw std::runtime_error("target prefill failed");
        auto * logits = llama_get_logits_ith(ctx.get(), 0);
        const auto * vocab = llama_model_get_vocab(model.get());
        const int size = llama_vocab_n_tokens(vocab);
        std::vector<llama_token> ids;
        for (int id = 0; id < size && ids.size() < 3; ++id) {
            if (!llama_vocab_is_eog(vocab, id)) ids.push_back(id);
        }
        common_json rows = common_json::array();
        const std::vector<std::pair<std::array<float, 3>, std::array<float, 3>>> cases = {
            {{0.55f, 0.35f, 0.10f}, {0.10f, 0.70f, 0.20f}},
            {{0.55f, 0.35f, 0.10f}, {1.00f, 0.00f, 0.00f}},
            {{0.55f, 0.35f, 0.10f}, {0.55f, 0.35f, 0.10f}},
            {{0.00f, 0.60f, 0.40f}, {0.50f, 0.50f, 0.00f}},
        };
        bool passed = true;
        for (const auto & [p, q] : cases) {
          for (bool rejection : {false, true}) {
            std::fill(logits, logits + size, -std::numeric_limits<float>::infinity());
            for (int i = 0; i < 3; ++i) if (p[i] > 0) logits[ids[i]] = std::log(p[i]);
            common_params_sampling params;
            params.seed = 8101;
            params.temp = 1.0f;
            params.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
            std::unique_ptr<common_sampler, decltype(&common_sampler_free)> sampler(common_sampler_init(model.get(), params), common_sampler_free);
            if (!sampler) throw std::runtime_error("sampler initialization failed");
            std::mt19937 generator(9101);
            std::discrete_distribution<int> propose(q.begin(), q.end());
            std::vector<llama_token_data> distribution;
            for (int i = 0; i < 3; ++i) if (q[i] > 0) distribution.push_back({ids[i], std::log(q[i]), q[i]});
            std::array<int, 3> observed = {0, 0, 0};
            int accepted = 0;
            for (int trial = 0; trial < trials; ++trial) {
                const auto draft = ids[propose(generator)];
                const auto result = rejection ? common_sampler_sample_and_accept_n_rejection(sampler.get(), ctx.get(), {0, 0}, {draft}, {distribution}) : common_sampler_sample_and_accept_n(sampler.get(), ctx.get(), std::vector<int>{0, 0}, std::vector<llama_token>{draft}, false);
                if (result.empty()) throw std::runtime_error("rejection sampler made no progress");
                auto found = std::find(ids.begin(), ids.end(), result.front());
                if (found == ids.end()) throw std::runtime_error("sample outside target support");
                observed[found - ids.begin()]++;
                accepted += result.size() == 2;
            }
            float acceptance = 0;
            for (int i = 0; i < 3; ++i) {
                acceptance += rejection ? std::min(p[i], q[i]) : p[i] * q[i];
                passed = passed && std::abs(float(observed[i]) / trials - p[i]) <= 0.035f;
            }
            passed = passed && std::abs(float(accepted) / trials - acceptance) <= 0.035f;
            rows.push_back({{"algorithm", rejection ? "rejection" : "sample-and-match"}, {"p", common_json::array({p[0],p[1],p[2]})}, {"q", common_json::array({q[0],q[1],q[2]})}, {"observed", common_json::array({observed[0],observed[1],observed[2]})}, {"accepted", accepted}, {"trials", trials}, {"expected_acceptance", acceptance}});
        }
          }
        llama_token eos = -1;
        for (int id = 0; id < size; ++id) if (llama_vocab_is_eog(vocab, id)) {eos = id; break;}
        if (eos < 0) throw std::runtime_error("target has no EOS");
        std::fill(logits, logits + size, -std::numeric_limits<float>::infinity());
        logits[eos] = 0;
        common_params_sampling params;
        params.seed = 8101;
        params.temp = 1.0f;
        params.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
        std::unique_ptr<common_sampler, decltype(&common_sampler_free)> sampler(common_sampler_init(model.get(), params), common_sampler_free);
        const std::vector<llama_token_data> distribution = {{eos, 0, 1}};
        const auto ending = common_sampler_sample_and_accept_n_rejection(sampler.get(), ctx.get(), {0, 0, 0}, {eos, eos}, {distribution, distribution});
        const auto matching = common_sampler_sample_and_accept_n(sampler.get(), ctx.get(), std::vector<int>{0, 0, 0}, std::vector<llama_token>{eos, eos}, false);
        const bool stopped = ending.size() == 1 && ending.front() == eos && matching.size() == 1 && matching.front() == eos;
        passed = passed && stopped;

        common_json top_p_rows = common_json::array();
        bool top_p_passed = true;
        const std::vector<top_p_case_spec> top_p_specs = {
            {"normal_top_p_09",         {COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE}, 0.90f,  0.7f,   0,  0, 0},
            {"wide_top_p_099",          {COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE}, 0.99f,  0.7f,   0,  0, 1},
            {"wide_top_p_099_spill",    {COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE}, 0.99f,  0.7f,   0,  0, 2},
            {"forced_tail_reversed",    {COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_P}, 0.995f, 1.6f,   0,  0, 3},
            {"forced_tail_min_keep512", {COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_P}, 0.995f, 1.2f, 512,  0, 4},
            {"post_sampling_probs",     {COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE}, 0.90f,  0.7f,   0, 16, 5},
        };
        for (const auto & spec : top_p_specs) {
            fill_top_p_logits(logits, size, spec.mode);
            common_params_sampling tp;
            tp.seed = 8101;
            tp.top_k = 0;
            tp.top_p = spec.top_p;
            tp.min_p = 0.0f;
            tp.typ_p = 1.0f;
            tp.temp = spec.temp;
            tp.min_keep = spec.min_keep;
            tp.n_probs = spec.n_probs;
            tp.samplers = spec.samplers;
            std::unique_ptr<common_sampler, decltype(&common_sampler_free)> smpl(common_sampler_init(model.get(), tp), common_sampler_free);
            if (!smpl) throw std::runtime_error("top_p sampler initialization failed");

            common_json draws = common_json::array();
            size_t kept_size = 0;
            uint64_t cand_hash = 14695981039346656037ull;
            double prob_sum = 0.0;
            bool case_ok = true;
            common_json top5 = common_json::array();

            for (int d = 0; d < 16; ++d) {
                const llama_token tok = common_sampler_sample(smpl.get(), ctx.get(), 0, false);
                draws.push_back(tok);
                if (d == 0) {
                    const auto * cur_p = common_sampler_get_candidates(smpl.get(), true);
                    kept_size = cur_p->size;
                    case_ok = case_ok && cur_p->sorted && kept_size > 0 && kept_size <= (size_t) size;
                    if (spec.min_keep > 0) {
                        case_ok = case_ok && kept_size >= (size_t) std::min(spec.min_keep, size);
                    }
                    bool found_sampled = false;
                    for (size_t i = 0; i < kept_size; ++i) {
                        const auto & item = cur_p->data[i];
                        case_ok = case_ok && std::isfinite(item.p) && item.p >= 0.0f && item.p <= 1.0f;
                        if (i > 0) {
                            case_ok = case_ok && cur_p->data[i - 1].p >= item.p;
                        }
                        if (item.id == tok && item.p > 0.0f) {
                            found_sampled = true;
                        }
                        prob_sum += double(item.p);
                        cand_hash = fnv1a_u32(cand_hash, uint32_t(item.id));
                        cand_hash = fnv1a_u32(cand_hash, float_bits(item.logit));
                        cand_hash = fnv1a_u32(cand_hash, float_bits(item.p));
                        if (i < 5) {
                            top5.push_back({{"id", item.id}, {"p_hex", hex_u32(float_bits(item.p))}});
                        }
                    }
                    case_ok = case_ok && found_sampled && std::abs(prob_sum - 1.0) <= 1e-3;
                }
            }

            // Direct llama_sampler_init_top_p boundary & raw post-top_p candidate hash
            std::vector<llama_token_data> raw_buf((size_t) size);
            for (int i = 0; i < size; ++i) {
                float l = logits[i];
                if (!spec.samplers.empty() && spec.samplers.front() == COMMON_SAMPLER_TYPE_TEMPERATURE) {
                    l /= spec.temp;
                }
                raw_buf[(size_t) i] = {i, l, 0.0f};
            }
            llama_token_data_array raw_arr = {raw_buf.data(), raw_buf.size(), -1, false};
            std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> raw_topp(
                llama_sampler_init_top_p(spec.top_p, (size_t) spec.min_keep), llama_sampler_free);
            llama_sampler_apply(raw_topp.get(), &raw_arr);
            uint64_t raw_hash = 14695981039346656037ull;
            float raw_cum = 0.0f;
            float raw_prev = 0.0f;
            for (size_t i = 0; i < raw_arr.size; ++i) {
                if (i + 1 == raw_arr.size) raw_prev = raw_cum;
                raw_cum += raw_arr.data[i].p;
                raw_hash = fnv1a_u32(raw_hash, uint32_t(raw_arr.data[i].id));
                raw_hash = fnv1a_u32(raw_hash, float_bits(raw_arr.data[i].logit));
                raw_hash = fnv1a_u32(raw_hash, float_bits(raw_arr.data[i].p));
            }
            const size_t min_k = (size_t) std::max<int32_t>(1, spec.min_keep);
            case_ok = case_ok && raw_arr.sorted && raw_arr.size == kept_size && raw_arr.size >= min_k;
            case_ok = case_ok && (raw_cum >= spec.top_p - 1e-5f || raw_arr.size == (size_t) size);
            if (raw_arr.size > min_k) {
                case_ok = case_ok && raw_prev < spec.top_p + 1e-5f;
            }
            top_p_passed = top_p_passed && case_ok;
            top_p_rows.push_back({
                {"name", spec.name},
                {"kept_size", kept_size},
                {"candidates_hash", hex_u64(cand_hash)},
                {"raw_top_p_hash", hex_u64(raw_hash)},
                {"post_prob_sum", prob_sum},
                {"top5_probs", top5},
                {"sampled_tokens", draws},
                {"passed", case_ok},
            });
        }

        // Full-vocab COMMON_SAMPLER_TYPE_TOP_P statistical rejection & sample-and-match check
        std::vector<llama_token> top_p_ids;
        for (int id = 0; id < size && top_p_ids.size() < 4; ++id) {
            if (!llama_vocab_is_eog(vocab, id)) top_p_ids.push_back(id);
        }
        const std::array<float, 4> base_p = {0.45f, 0.35f, 0.15f, 0.05f};
        const std::array<float, 3> trunc_p = {0.45f / 0.95f, 0.35f / 0.95f, 0.15f / 0.95f};
        const std::array<float, 3> draft_q = {0.20f, 0.50f, 0.30f};
        const int tp_trials = std::min(trials, 2000);
        common_json top_p_stat_rows = common_json::array();
        for (bool rejection : {false, true}) {
            std::fill(logits, logits + size, -30.0f);
            for (int i = 0; i < 4; ++i) logits[top_p_ids[i]] = std::log(base_p[i]);
            common_params_sampling tp;
            tp.seed = 8101;
            tp.top_k = 0;
            tp.top_p = 0.90f;
            tp.min_p = 0.0f;
            tp.typ_p = 1.0f;
            tp.temp = 1.0f;
            tp.min_keep = 0;
            tp.samplers = {COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE};
            std::unique_ptr<common_sampler, decltype(&common_sampler_free)> smpl(common_sampler_init(model.get(), tp), common_sampler_free);
            if (!smpl) throw std::runtime_error("top_p statistical sampler initialization failed");
            std::mt19937 gen(9201);
            std::discrete_distribution<int> propose(draft_q.begin(), draft_q.end());
            std::vector<llama_token_data> q_dist;
            for (int i = 0; i < 3; ++i) q_dist.push_back({top_p_ids[i], std::log(draft_q[i]), draft_q[i]});
            std::array<int, 3> obs = {0, 0, 0};
            int acc = 0;
            for (int t = 0; t < tp_trials; ++t) {
                const auto draft = top_p_ids[propose(gen)];
                const auto res = rejection
                    ? common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx.get(), {0, 0}, {draft}, {q_dist})
                    : common_sampler_sample_and_accept_n(smpl.get(), ctx.get(), std::vector<int>{0, 0}, std::vector<llama_token>{draft}, false);
                if (res.empty()) throw std::runtime_error("top_p sampler made no progress");
                auto found = std::find(top_p_ids.begin(), top_p_ids.begin() + 3, res.front());
                if (found == top_p_ids.begin() + 3) throw std::runtime_error("top_p sample escaped truncated support");
                obs[found - top_p_ids.begin()]++;
                acc += res.size() == 2;
            }
            float exp_acc = 0.0f;
            bool stat_ok = true;
            for (int i = 0; i < 3; ++i) {
                exp_acc += rejection ? std::min(trunc_p[i], draft_q[i]) : trunc_p[i] * draft_q[i];
                stat_ok = stat_ok && std::abs(float(obs[i]) / tp_trials - trunc_p[i]) <= 0.05f;
            }
            stat_ok = stat_ok && std::abs(float(acc) / tp_trials - exp_acc) <= 0.05f;
            top_p_passed = top_p_passed && stat_ok;
            top_p_stat_rows.push_back({
                {"algorithm", rejection ? "rejection" : "sample-and-match"},
                {"observed", common_json::array({obs[0], obs[1], obs[2]})},
                {"accepted", acc},
                {"trials", tp_trials},
                {"expected_acceptance", exp_acc},
                {"passed", stat_ok},
            });
        }

        passed = passed && top_p_passed;
        std::cout << common_json({
            {"status", passed ? "passed" : "failed"},
            {"distribution_cases", rows},
            {"eos_stopped", stopped},
            {"eos_returned_tokens", ending},
            {"match_eos_returned_tokens", matching},
            {"top_p_passed", top_p_passed},
            {"top_p_cases", top_p_rows},
            {"top_p_stat_cases", top_p_stat_rows},
            {"device", device},
            {"scope", "actual common rejection and sample-and-match samplers with controlled target logits including COMMON_SAMPLER_TYPE_TOP_P; neural drafter behavior requires separate native requests"}
        }).dump() << std::endl;
        return passed ? 0 : 2;
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
