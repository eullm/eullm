#include "wrapper_common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <stdint.h>
#include <vector>

#include "llama.cpp/common/chat.h"
#include "llama.cpp/common/common.h"
#include "llama.cpp/common/fit.h"
#include "llama.cpp/common/json.h"
#include "llama.cpp/common/json-schema-to-grammar.h"
#include "llama.cpp/common/log.h"
#include "llama.cpp/common/speculative.h"
#include "llama.cpp/include/llama.h"
#include "llama.cpp/src/llama-ext.h"
#include "wrapper_utils.h"

// EuLLM: the output parser of a rendered chat prompt (llama_rs_chat_parser in
// wrapper_common.h): what common_chat_parse needs, kept from the render.
struct llama_rs_chat_parser {
    common_chat_parser_params params;
};

extern "C" llama_rs_status llama_rs_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar) {
    if (!schema_json || !out_grammar) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_grammar = nullptr;
    try {
        const auto schema = common_json::parse(schema_json);
        const auto grammar = json_schema_to_grammar(schema, force_gbnf);
        *out_grammar = llama_rs_dup_string(grammar);
        return *out_grammar ? LLAMA_RS_STATUS_OK : LLAMA_RS_STATUS_ALLOCATION_FAILED;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" void llama_rs_string_free(char * ptr) {
    if (ptr) {
        std::free(ptr);
    }
}

// EuLLM addition: OpenAI-compatible chat template application: messages and
// tools arrive as the request's own JSON, so tool roles, assistant
// tool_calls in history and tool definitions all flow through llama.cpp's
// oaicompat parsers instead of a lossy (role, content) projection. Returns,
// alongside the prompt, the output-format descriptor triple (format id,
// saved PEG parser, generation prompt) that llama_rs_chat_parse needs to
// turn the model's raw output back into structured content /
// reasoning_content / tool_calls.
extern "C" llama_rs_status llama_rs_apply_chat_template_oai(
    const struct llama_model * model,
    const char * messages_json,
    const char * tools_json,
    const char * tool_choice,
    bool add_generation_prompt,
    bool enable_thinking,
    bool * out_was_explicit,
    char ** out_prompt,
    int32_t * out_format,
    llama_rs_chat_parser ** out_parser,
    char ** out_generation_prompt,
    char ** out_thinking_start_tag,
    char ** out_thinking_end_tag) {
    if (!model || !messages_json || !out_was_explicit || !out_prompt || !out_format ||
        !out_parser || !out_generation_prompt || !out_thinking_start_tag || !out_thinking_end_tag) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_was_explicit = false;
    *out_prompt = nullptr;
    *out_format = 0;
    *out_parser = nullptr;
    *out_generation_prompt = nullptr;
    *out_thinking_start_tag = nullptr;
    *out_thinking_end_tag = nullptr;

    try {
        auto tmpls = common_chat_templates_init(model, /* chat_template_override */ "");
        *out_was_explicit = common_chat_templates_was_explicit(tmpls.get());
        // EuLLM: the parser matches the model's special tokens as text. Since
        // llama.cpp #29307 (b12632) a parser built with the vocabulary's
        // specials matches them by token id only, and llama_rs_chat_parse
        // reads text, the pieces the engine streamed: Gemma 4's
        // <|channel>thought and Inkling's blocks never matched, and the
        // answer came back whole, generation prompt included (24-11-2026).
        // Without the specials a token parser is a literal, as before #29307.
        common_chat_templates_set_specials(tmpls.get(), common_peg_tokens());

        common_chat_templates_inputs inputs;
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.enable_thinking = enable_thinking;
        // Matches llama-server's default: reasoning is extracted to
        // reasoning_content, and templates that strip prior-turn reasoning
        // from the history do so.
        inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages_json));
        if (tools_json && tools_json[0] != '\0') {
            inputs.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools_json));
        }
        if (tool_choice && tool_choice[0] != '\0') {
            // Since b12767 the parser takes the request's JSON value and the tools
            // (for the named-function and allowed_tools forms); the engine passes
            // "auto", "none" or "required", a JSON string.
            inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(
                common_json(std::string(tool_choice)), inputs.tools);
        }

        const auto params = common_chat_templates_apply(tmpls.get(), inputs);

        *out_prompt = llama_rs_dup_string(params.prompt.str());
        if (!*out_prompt) {
            return LLAMA_RS_STATUS_ALLOCATION_FAILED;
        }
        *out_format = (int32_t) params.format;
        // Since llama.cpp #30210 the parser is a C++ object with no saved form,
        // so it is handed over as a handle. Whether reasoning is split out of
        // the content is decided here, by inputs.reasoning_format above.
        auto * parser = new llama_rs_chat_parser();
        parser->params = common_chat_parser_params(params);
        parser->params.parser = params.parser;
        *out_parser = parser;
        *out_generation_prompt = llama_rs_dup_string(params.generation_prompt);
        if (!params.thinking_start_tag.empty()) {
            *out_thinking_start_tag = llama_rs_dup_string(params.thinking_start_tag);
        }
        if (!params.thinking_end_tags.empty()) {
            *out_thinking_end_tag = llama_rs_dup_string(params.thinking_end_tags.front());
        }
        return LLAMA_RS_STATUS_OK;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

// EuLLM addition: parse a model's raw output with the parser returned by
// llama_rs_apply_chat_template_oai. Model-free: the parser is only read, so
// the render and the parse can run on different threads at different times.
// Returns the parsed message as OpenAI-compatible JSON
// ({"role","content","reasoning_content","tool_calls",...}).
extern "C" llama_rs_status llama_rs_chat_parse(
    const char * input,
    bool is_partial,
    const llama_rs_chat_parser * parser,
    char ** out_json) {
    if (!input || !out_json) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_json = nullptr;
    try {
        // No parser: the output is plain content.
        static const common_chat_parser_params content_only;
        const common_chat_parser_params & params = parser ? parser->params : content_only;

        common_chat_msg msg;
        try {
            msg = common_chat_parse(common_chat_input(std::string(input)), is_partial, params);
        } catch (const std::exception &) {
            if (is_partial) {
                return LLAMA_RS_STATUS_EXCEPTION;
            }
            // The strict parse of a complete output throws on any unparsed
            // remainder ("unparsed peg-native output: ..."), even when the
            // tool calls themselves were captured fine — seen in the wild on
            // a second-round tool call whose surrounding text the grammar
            // did not expect. The partial path extracts whatever AST nodes
            // were recognized instead of throwing, which salvages the calls;
            // only if that also fails is the output truly unparseable.
            msg = common_chat_parse(common_chat_input(std::string(input)), /* is_partial */ true, params);
            if (msg.empty()) {
                // The salvage captured nothing; let the caller fall back to
                // the raw text rather than returning an empty message.
                return LLAMA_RS_STATUS_EXCEPTION;
            }
        }
        *out_json = llama_rs_dup_string(msg.to_json_oaicompat().dump());
        return *out_json ? LLAMA_RS_STATUS_OK : LLAMA_RS_STATUS_ALLOCATION_FAILED;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" void llama_rs_chat_parser_free(llama_rs_chat_parser * parser) {
    delete parser;
}

// EuLLM addition: renders `n_messages` role/content pairs through the
// model's own chat template. See wrapper_common.h for the full contract.
extern "C" llama_rs_status llama_rs_apply_chat_template(
    const struct llama_model * model,
    const char * const * roles,
    const char * const * contents,
    size_t n_messages,
    bool add_generation_prompt,
    bool enable_thinking,
    bool * out_was_explicit,
    char ** out_prompt,
    char ** out_thinking_start_tag,
    char ** out_thinking_end_tag) {
    if (!model || !roles || !contents || !out_was_explicit || !out_prompt ||
        !out_thinking_start_tag || !out_thinking_end_tag) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_was_explicit = false;
    *out_prompt = nullptr;
    *out_thinking_start_tag = nullptr;
    *out_thinking_end_tag = nullptr;

    try {
        auto tmpls = common_chat_templates_init(model, /* chat_template_override */ "");
        *out_was_explicit = common_chat_templates_was_explicit(tmpls.get());

        common_chat_templates_inputs inputs;
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.enable_thinking = enable_thinking;
        inputs.messages.reserve(n_messages);
        for (size_t i = 0; i < n_messages; i++) {
            common_chat_msg msg;
            msg.role = roles[i] ? roles[i] : "";
            msg.content = contents[i] ? contents[i] : "";
            inputs.messages.push_back(std::move(msg));
        }

        const auto params = common_chat_templates_apply(tmpls.get(), inputs);

        *out_prompt = llama_rs_dup_string(params.prompt.str());
        if (!*out_prompt) {
            return LLAMA_RS_STATUS_ALLOCATION_FAILED;
        }
        if (!params.thinking_start_tag.empty()) {
            *out_thinking_start_tag = llama_rs_dup_string(params.thinking_start_tag);
        }
        if (!params.thinking_end_tags.empty()) {
            *out_thinking_end_tag = llama_rs_dup_string(params.thinking_end_tags.front());
        }
        return LLAMA_RS_STATUS_OK;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root) {
    try {
        return llama_sampler_init_grammar(vocab, grammar_str, grammar_root);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar_lazy(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        std::vector<std::string> trigger_patterns;
        trigger_patterns.reserve(num_trigger_words);
        for (size_t i = 0; i < num_trigger_words; ++i) {
            const char * word = trigger_words ? trigger_words[i] : nullptr;
            if (word && word[0] != '\0') {
                trigger_patterns.push_back(regex_escape(word));
            }
        }
        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & pattern : trigger_patterns) {
            trigger_patterns_c.push_back(pattern.c_str());
        }
        return llama_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns_c.data(),
            trigger_patterns_c.size(),
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        return llama_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns,
            num_trigger_patterns,
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" llama_rs_status llama_rs_sampler_accept(struct llama_sampler * sampler, llama_token token) {
    if (!sampler) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    try {
        llama_sampler_accept(sampler, token);
        return LLAMA_RS_STATUS_OK;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

// Thin pass-through to llama.cpp's common_fit_params (a C++ symbol in libcommon).
// Returns common_params_fit_status as an int: 0 = success, 1 = failure, 2 = error.
extern "C" int llama_rs_fit_params(
    const char * path_model,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    const void * extra,
    enum ggml_log_level log_level) {
    // extra: a second model fit alongside the main one (e.g. an MTP draft
    // context). We don't drive that path through this wrapper yet, so
    // nullptr — same as every other caller that isn't fitting a pair.
    // EuLLM: a list of files since llama.cpp b12283 (#31185, a model's per-layer embeddings may be a file of
    // their own); EuLLM fits one GGUF, whose split parts llama.cpp finds by itself.
    return static_cast<int>(common_fit_params(
        std::vector<std::string>{ path_model },
        mparams,
        cparams,
        tensor_split,
        tensor_buft_overrides,
        margins,
        n_ctx_min,
        static_cast<const common_fit_extra_model *>(extra),
        log_level));
}

// EuLLM addition: see wrapper_common.h. Measures with no_alloc and
// load_mode NONE, so nothing is allocated and the weights are not read.
extern "C" int llama_rs_fit_measure(
    const char * path_model,
    const struct llama_model_params * mparams,
    const struct llama_context_params * cparams,
    size_t * out_model,
    size_t * out_context,
    size_t * out_compute,
    int64_t * out_free,
    size_t max_devices,
    size_t * out_n_devices) {
    if (!path_model || !mparams || !cparams || !out_n_devices) {
        return 1;
    }
    *out_n_devices = 0;
    try {
        const auto rows = common_fit_measure(
            std::vector<std::string>{ path_model }, mparams, cparams, nullptr, nullptr, GGML_LOG_LEVEL_ERROR);
        size_t n = 0;
        for (const auto & row : rows) {
            if (row.kind != common_memory_breakdown_row::DEVICE || n >= max_devices) {
                continue;
            }
            out_model[n]   = row.model;
            out_context[n] = row.context;
            out_compute[n] = row.compute;
            out_free[n]    = row.free;
            n++;
        }
        *out_n_devices = n;
        return 0;
    } catch (const std::exception &) {
        return 1;
    }
}

// EuLLM fix: common_memory_breakdown_print's table is emitted via LOG_TRC
// (common/log.h), gated by a *separate* verbosity threshold
// (common_log_verbosity_thold, default LOG_LEVEL_INFO) that the upstream
// wrapper below never touched — the table was silently dropped before it
// ever reached any llama_log_set callback, regardless of what that
// callback did. Temporarily raising the threshold to LOG_LEVEL_TRACE lets
// the table through; restored after so nothing else on the process gets
// noisier. common_log_set_verbosity_thold is documented as not
// thread-safe (mutates global state), same caveat as common_fit_params.
extern "C" void llama_rs_memory_breakdown_print(const struct llama_context * ctx) {
    const int prev_thold = common_log_get_verbosity_thold();
    common_log_set_verbosity_thold(LOG_LEVEL_TRACE);
    common_memory_breakdown_print(ctx);
    common_log_set_verbosity_thold(prev_thold);
}

extern "C" bool llama_rs_moe_cache_counts(
    struct llama_context * ctx,
    uint64_t * hits,
    uint64_t * misses,
    uint64_t * bytes) {
    return llama_get_moe_cache_counts(ctx, hits, misses, bytes);
}

extern "C" void llama_rs_set_keep_graphs(struct llama_context * ctx, int32_t n) {
    llama_set_keep_graphs(ctx, n);
}

struct llama_rs_mtp_speculative {
    common_params_speculative params;
    common_speculative * spec = nullptr;
    // common_speculative_process takes a common_batch since b11370; the
    // target's llama_batch is copied into this one, kept to reuse its storage.
    common_batch batch_in;
    std::vector<llama_token> prompt;
    std::vector<llama_token> draft;
    std::vector<float> sure; // EuLLM: how sure the drafter is of each token of draft
    size_t last_draft_len = 0;
    bool draft_pending = false;
};

static constexpr llama_seq_id LLAMA_RS_MTP_SEQ_ID = 0;

static bool llama_rs_mtp_batch_compatible(const struct llama_batch & batch) {
    if (batch.n_tokens <= 0 || !batch.token || batch.embd || !batch.pos || !batch.n_seq_id ||
        !batch.seq_id) {
        return false;
    }
    for (int32_t k = 0; k < batch.n_tokens; ++k) {
        if (batch.n_seq_id[k] != 1 || !batch.seq_id[k] ||
            batch.seq_id[k][0] != LLAMA_RS_MTP_SEQ_ID) {
            return false;
        }
    }
    return true;
}

static void llama_rs_assign_tokens(
    std::vector<llama_token> & dst,
    const llama_token * tokens,
    size_t count) {
    if (count == 0) {
        dst.clear();
        return;
    }
    dst.assign(tokens, tokens + count);
}

extern "C" struct llama_rs_mtp_speculative * llama_rs_mtp_speculative_init(
    struct llama_context * ctx_tgt,
    struct llama_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min) {
    if (!ctx_tgt || !ctx_dft || n_max <= 0 || n_min < 0 || n_min > n_max) {
        return nullptr;
    }

    try {
        auto wrapper = std::make_unique<llama_rs_mtp_speculative>();
        // EuLLM: a DFlash draft model goes through the same calls. draft-dflash runs DFlash2,
        // DSpark and LiliCorr too, each with the driver of its head.
        char arch[32] = {};
        const bool dflash = llama_model_meta_val_str(
            llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch)) >= 0 &&
            std::strcmp(arch, "dflash") == 0;
        wrapper->params.types = {
            dflash ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH : COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        wrapper->params.draft.ctx_tgt = ctx_tgt;
        wrapper->params.draft.ctx_dft = ctx_dft;
        wrapper->params.draft.n_max = n_max;
        wrapper->params.draft.n_min = n_min;
        wrapper->params.draft.p_min = p_min;

        wrapper->spec = common_speculative_init(wrapper->params, 1);
        if (!wrapper->spec) {
            return nullptr;
        }
        wrapper->batch_in = common_batch(ctx_tgt);

        return wrapper.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void llama_rs_mtp_speculative_free(struct llama_rs_mtp_speculative * spec) {
    if (!spec) {
        return;
    }
    if (spec->spec) {
        common_speculative_free(spec->spec);
        spec->spec = nullptr;
    }
    delete spec;
}

extern "C" llama_rs_status llama_rs_mtp_speculative_begin(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0)) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        llama_rs_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        common_speculative_begin(spec->spec, LLAMA_RS_MTP_SEQ_ID, spec->prompt);
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_process(
    struct llama_rs_mtp_speculative * spec,
    const struct llama_batch * batch) {
    if (!spec || !spec->spec || !batch) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    if (!llama_rs_mtp_batch_compatible(*batch)) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        spec->batch_in.clear();
        for (int32_t k = 0; k < batch->n_tokens; ++k) {
            spec->batch_in.add(batch->token[k], batch->pos[k], batch->seq_id[k][0],
                               batch->logits && batch->logits[k] != 0);
        }
        return common_speculative_process(spec->spec, spec->batch_in)
            ? LLAMA_RS_STATUS_OK
            : LLAMA_RS_STATUS_EXCEPTION;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_draft(
    struct llama_rs_mtp_speculative * spec,
    llama_pos n_past,
    llama_token id_last,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count,
    llama_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0) ||
        !out_tokens_count || n_past < 0 || out_tokens_capacity == 0) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        if (spec->draft_pending) {
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }
        llama_rs_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->draft.clear();
        spec->sure.clear();
        spec->last_draft_len = 0;

        auto & params = common_speculative_get_draft_params(spec->spec, LLAMA_RS_MTP_SEQ_ID);
        params = {
            true,
            // EuLLM: no more than the caller has room for, so that it can ask for a shorter draft
            (int32_t) std::min<size_t>(spec->params.draft.n_max, out_tokens_capacity),
            n_past,
            id_last,
            &spec->prompt,
            &spec->draft,
        };
        params.result_p = &spec->sure;

        common_speculative_draft(spec->spec);

        *out_tokens_count = spec->draft.size();
        if (spec->draft.size() > out_tokens_capacity) {
            return LLAMA_RS_STATUS_ALLOCATION_FAILED;
        }
        if (!spec->draft.empty() && !out_tokens) {
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }
        if (!spec->draft.empty()) {
            std::memcpy(out_tokens, spec->draft.data(), spec->draft.size() * sizeof(llama_token));
        }
        spec->last_draft_len = spec->draft.size();
        spec->draft_pending = !spec->draft.empty();
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" size_t llama_rs_mtp_speculative_sure(
    const struct llama_rs_mtp_speculative * spec,
    float * out,
    size_t out_capacity) {
    if (!spec || !out) {
        return 0;
    }
    const size_t n = std::min({ spec->sure.size(), spec->draft.size(), out_capacity });
    std::copy_n(spec->sure.begin(), n, out);
    return n;
}

extern "C" llama_rs_status llama_rs_mtp_speculative_accept(
    struct llama_rs_mtp_speculative * spec,
    uint16_t n_accepted) {
    if (!spec || !spec->spec) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    if (!spec->draft_pending || n_accepted > spec->last_draft_len) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        common_speculative_accept(spec->spec, LLAMA_RS_MTP_SEQ_ID, n_accepted);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}
