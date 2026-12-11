#pragma once

// Learned PHOTON hierarchy. The encoder and local decoder share the original
// weights, while their KV states and their attention spans are independent.
class LearnedHierarchy {
public:
    LearnedHierarchy(const fs::path & path, int width, const json & description) : width(width) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "could not open the learned PHOTON weights");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read learned PHOTON weights");
        const auto uint_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto optional_uint_value = [&](const char * name, uint32_t fallback) {
            const auto key = gguf_find_key(header.get(), name);
            if (key < 0) {
                return fallback;
            }
            require(gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto string_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_STRING,
                    "invalid PHOTON string metadata");
            return std::string(gguf_get_val_str(header.get(), key));
        };
        chunk = uint_value("photon.chunk_size");
        prefix = uint_value("photon.prefix_tokens");
        rank = uint_value("photon.rank");
        prompt_tail = description.value("prompt_tail_tokens", 0);
        retrieval_tokens = description.value("retrieval_tokens", 0);
        tool_context_tokens = description.value("tool_context_tokens", 0);
        active_turn_tokens = description.value("active_turn_tokens", 0);
        require(retrieval_tokens >= 0 && retrieval_tokens <= 64 &&
                    tool_context_tokens >= 0 && tool_context_tokens <= 768 &&
                    active_turn_tokens >= 0 && active_turn_tokens <= 512,
                "invalid bounded PHOTON context support");
        if (prompt_tail != 0) {
            require(prompt_tail >= 1 && prompt_tail < chunk && uint_value("photon.prompt_tail_tokens") == static_cast<uint32_t>(prompt_tail),
                    "invalid learned PHOTON prompt alignment");
        }
        const auto sidecar_architecture = string_value("general.architecture");
        require((sidecar_architecture == "inkling2_photon" || sidecar_architecture == "photon_hiergen") &&
                    string_value("photon.source_sha256") == description.at("source_sha256") &&
                    uint_value("photon.training_steps") == description.at("training_steps") &&
                    uint_value("photon.training_steps") > 0 &&
                    chunk >= groups && chunk <= 2048 && chunk % groups == 0 &&
                    prefix >= 2 && prefix <= 32 && rank >= 1 && rank <= 256 &&
                    chunk == description.at("chunk_size") && prefix == description.at("prefix_tokens"),
                "learned PHOTON metadata does not match the manifest");
        const auto read = [&](const char * name, int columns, int rows = 1) {
            const auto index = gguf_find_tensor(header.get(), name);
            require(index >= 0 && gguf_get_tensor_type(header.get(), index) == GGML_TYPE_F32,
                    "missing learned PHOTON tensor");
            const auto * shape = gguf_get_tensor_ne(header.get(), index);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid learned PHOTON tensor shape");
            std::vector<float> values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index));
            require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))) &&
                        std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
                    "invalid learned PHOTON tensor data");
            return values;
        };
        chunk_weights = read("photon.chunk_weights", chunk);
        chunk_down = read("photon.chunk_down", groups * width, rank);
        chunk_up = read("photon.chunk_up", rank, width);
        converter_down = read("photon.converter_down", width, rank);
        converter_up = read("photon.converter_up", rank, prefix * width);
        converter_gate = read("photon.converter_gate", width, prefix);
        converter_bias = read("photon.converter_bias", width, prefix);
        if (gguf_find_tensor(header.get(), "photon.salience") >= 0) {
            salience = read("photon.salience", width);
        }
        mtp_steps = static_cast<int>(optional_uint_value("photon.mtp_steps", 0));
        mtp_rank = static_cast<int>(optional_uint_value("photon.mtp_rank", static_cast<uint32_t>(rank)));
        require(mtp_steps >= 0 && mtp_steps <= 4, "invalid learned PHOTON MTP step count");
        if (description.contains("mtp_steps")) {
            require(description.at("mtp_steps") == mtp_steps,
                    "learned PHOTON MTP metadata does not match the manifest");
        }
        if (mtp_steps > 0) {
            require(mtp_rank >= 1 && mtp_rank <= 256, "invalid learned PHOTON MTP rank");
            mtp_down = read("photon.mtp_down", 2 * width, mtp_rank);
            mtp_up = read("photon.mtp_up", mtp_rank, mtp_steps * width);
        }
        scale = read("photon.embedding_rms", 1).front();
        require(scale > 0 &&
                    std::abs(std::accumulate(chunk_weights.begin(), chunk_weights.end(), 0.0) - 1.0) < 1e-4 &&
                    std::all_of(chunk_weights.begin(), chunk_weights.end(), [](float value) { return value >= 0; }),
                "invalid learned PHOTON chunk normalization");
    }

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        // Scratch buffers reused across chunks: flat/logits are fully
        // overwritten each call; pooled must still be zeroed (partial chunks
        // leave leading groups untouched). Single-threaded use only.
        float * flat = reserve_scratch(scratch_flat_, static_cast<size_t>(count) * width);
        float * logits = reserve_scratch(scratch_logits_, count);
        float * pooled = reserve_scratch(scratch_pooled_, static_cast<size_t>(groups) * width);
        std::fill(pooled, pooled + static_cast<size_t>(groups) * width, 0.0f);
        const float salience_denom = scale * std::sqrt(static_cast<float>(width));
        for (int i = 0; i < count; ++i) {
            // block_predictions() trains the chunker on Inkling2LoopNormedEmbedding outputs.
            // Binds the returned prvalue by const reference: lifetime-extended,
            // no copy, read-only use below.
            const auto & row = weights.normalized_embedding(tokens[i]);
            float * group = pooled + ((pad + i) / group_size) * width;
            float score = 0.0f;
            if (!salience.empty()) {
                score = std::inner_product(salience.begin(), salience.end(), row.begin(), 0.0f) / salience_denom;
            }
            for (int j = 0; j < width; ++j) {
                group[j] += row[j] / group_size;
                flat[static_cast<size_t>(i) * width + j] = row[j];
            }
            logits[i] = std::log(std::max(chunk_weights[pad + i], 1.0e-20f)) + score;
        }
        float maximum = logits[0];
        for (int i = 1; i < count; ++i) {
            maximum = std::max(maximum, logits[i]);
        }
        std::vector<float> mean(width, 0.0f);
        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float weight = std::exp(logits[i] - maximum);
            sum += weight;
            const float * row = flat + static_cast<size_t>(i) * width;
            for (int j = 0; j < width; ++j) {
                mean[j] += row[j] * weight;
            }
        }
        float * down_proj = reserve_scratch(scratch_mid_, static_cast<size_t>(rank));
        multiply_into(chunk_down, pooled, static_cast<size_t>(groups) * width, down_proj);
        float * delta = reserve_scratch(scratch_out_, width);
        multiply_into(chunk_up, down_proj, rank, delta);
        for (int i = 0; i < width; ++i) {
            mean[i] = mean[i] / sum + delta[i];
        }
        return normalize(std::move(mean), scale);
    }

    std::vector<std::vector<float>> condition(std::vector<float> parent) const {
        parent = normalize(std::move(parent), 1.0f);
        float * down = reserve_scratch(scratch_mid_, static_cast<size_t>(rank));
        multiply_into(converter_down, parent.data(), width, down);
        float * expanded = reserve_scratch(scratch_out_, static_cast<size_t>(prefix) * width);
        multiply_into(converter_up, down, rank, expanded);
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i) {
            for (int j = 0; j < width; ++j) {
                const int k = i * width + j;
                rows[i][j] = scale * (parent[j] * converter_gate[k] + expanded[k] + converter_bias[k]);
            }
        }
        return rows;
    }

    bool has_learned_converter() const {
        const auto any_nz = [](const std::vector<float> & v) {
            return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; });
        };
        return any_nz(chunk_down) || any_nz(chunk_up) ||
               any_nz(converter_down) || any_nz(converter_up) || any_nz(converter_bias);
    }

    bool has_mtp() const {
        return mtp_steps > 0;
    }

    std::vector<float> predict_mtp(const std::vector<float> & hidden,
                                   const std::vector<float> & token_emb,
                                   int steps) const {
        require(steps > 0 && steps <= mtp_steps, "invalid MTP draft step count");
        require(static_cast<int>(hidden.size()) == width &&
                    static_cast<int>(token_emb.size()) == width,
                "invalid MTP input state width");
        const float hidden_rms = std::max(rms(hidden), 1.0e-6f);
        const float emb_rms = std::max(rms(token_emb), 1.0e-6f);
        // Fully overwritten below; scratch_out_ is free here (no live value
        // crosses into predict_mtp) and prefix >= 2 always fits 2*width.
        float * input = reserve_scratch(scratch_out_, static_cast<size_t>(2) * width);
        for (int i = 0; i < width; ++i) {
            input[i] = hidden[i] / hidden_rms;
            input[width + i] = token_emb[i] / emb_rms;
        }
        float * latent = reserve_scratch(scratch_mid_, static_cast<size_t>(mtp_rank));
        multiply_into(mtp_down, input, static_cast<size_t>(2) * width, latent);
        for (int i = 0; i < mtp_rank; ++i) {
            latent[i] = silu(latent[i]);
        }
        std::vector<float> states(static_cast<size_t>(steps) * width);
        for (int row = 0; row < steps * width; ++row) {
            states[row] = hidden_rms * std::inner_product(
                latent, latent + mtp_rank,
                mtp_up.begin() + static_cast<size_t>(row) * mtp_rank, 0.0f);
        }
        return states;
    }

    int chunk = 0;
    int prefix = 0;
    int prompt_tail = 0;
    int retrieval_tokens = 0;
    int tool_context_tokens = 0;
    int active_turn_tokens = 0;
    int mtp_steps = 0;
    int mtp_rank = 0;

private:
    static float silu(float x) {
        return x >= 0.0f ? x / (1.0f + std::exp(-x))
                         : (x * std::exp(x)) / (1.0f + std::exp(x));
    }

    static void multiply_into(const std::vector<float> & matrix, const float * input, size_t n,
                              float * output) {
        const size_t rows = matrix.size() / n;
        const float * m = matrix.data();
        for (size_t i = 0; i < rows; ++i) {
            const float * row = m + i * n;
            float acc = 0.0f;
            for (size_t j = 0; j < n; ++j) acc += input[j] * row[j];
            output[i] = acc;
        }
    }

    static std::vector<float> normalize(std::vector<float> row, float scale) {
        const float factor = scale / std::max(rms(row), 1.0e-6f);
        for (float & value : row) {
            value *= factor;
        }
        return row;
    }

    static constexpr int groups = 4;

    // Grows a scratch buffer to at least n floats and returns writable
    // storage. Content is uninitialized: callers fully overwrite it.
    static float * reserve_scratch(std::vector<float> & buffer, size_t n) {
        if (buffer.size() < n) buffer.resize(n);
        return buffer.data();
    }

    int width;
    int rank = 0;
    float scale = 0.0f;
    std::vector<float> chunk_weights, chunk_down, chunk_up, salience;
    std::vector<float> converter_down, converter_up, converter_gate, converter_bias;
    std::vector<float> mtp_down, mtp_up;
    mutable std::vector<float> scratch_flat_, scratch_logits_;
    mutable std::vector<float> scratch_mid_, scratch_out_, scratch_pooled_;
};

// Tool schemas belong to the control plane. When explicitly enabled, keep
// the declaration as a small fixed prefix so the locally decoded tool call
// is conditioned on its exact name and argument schema.
static std::vector<llama_token> photon_tool_prefix(const llama_vocab * vocab,
                                                   const std::vector<llama_token> & prompt,
                                                   int archived, int limit) {
    if (archived == 0 || limit == 0) {
        return {};
    }
    constexpr std::string_view declaration = "<|message_system|>tool_declare<|content_xml|>";
    constexpr std::string_view end = "<|end_message|>";
    llama_token start[16], stop;
    const int count = llama_tokenize(vocab, declaration.data(), declaration.size(), start, 16, false, true);
    if (count <= 0 || llama_tokenize(vocab, end.data(), end.size(), &stop, 1, false, true) != 1) {
        return {};
    }
    const auto header_end = prompt.begin() + std::min(archived, count + 2);
    const auto first = std::search(prompt.begin(), header_end, start, start + count);
    if (first == header_end) {
        return {};
    }
    const auto maximum = std::min(prompt.begin() + archived, first + std::min(limit, archived - int(first - prompt.begin())));
    if (maximum - first <= count) {
        return {};
    }
    const auto last = std::find(first + count, maximum, stop);
    return last == maximum ? std::vector<llama_token>{} : std::vector<llama_token>(first, last + 1);
}

struct PhotonTurnState {
    int tail;
    std::vector<llama_token> prefix;
};

// Preserve the active request and latest complete call/result pair when they
// would otherwise be cut by compression. These are original framed tokens,
// with a hard budget. The volatile tool result itself is never fabricated.
static PhotonTurnState photon_turn_state(const llama_vocab * vocab, const std::vector<llama_token> & prompt,
                                          int tail, int chunk, int limit) {
    PhotonTurnState result{tail, {}};
    const int length = static_cast<int>(prompt.size());
    if (limit == 0 || length <= chunk) {
        return result;
    }
    const auto boundary = [&](std::string_view text) {
        llama_token token = LLAMA_TOKEN_NULL;
        if (llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) != 1) {
            return LLAMA_TOKEN_NULL;
        }
        return token;
    };
    const auto user = boundary("<|message_user|>");
    const auto model = boundary("<|message_model|>");
    const auto tool = boundary("<|message_tool|>");
    const auto end = boundary("<|end_message|>");
    const auto user_it = user != LLAMA_TOKEN_NULL
        ? std::find(prompt.rbegin(), prompt.rend(), user) : prompt.rend();
    if (user_it != prompt.rend()) {
        const auto request_first = user_it.base() - 1;
        const auto result_it = tool != LLAMA_TOKEN_NULL
            ? std::find(prompt.rbegin(), user_it, tool) : user_it;
        if (result_it == user_it) {
            // Keep the whole latest request when it fits a short local tail.
            const int from_request = static_cast<int>(prompt.end() - request_first);
            if (from_request <= chunk / 2) {
                result.tail = std::max(tail, from_request);
            }
            return result;
        }
        const auto tool_first = result_it.base() - 1;
        const auto call_it = model != LLAMA_TOKEN_NULL
            ? std::find(std::make_reverse_iterator(tool_first),
                        std::make_reverse_iterator(request_first), model)
            : std::make_reverse_iterator(request_first);
        const auto call_first = call_it == std::make_reverse_iterator(request_first) ? tool_first : call_it.base() - 1;
        const auto tool_end = end != LLAMA_TOKEN_NULL
            ? std::find(tool_first, prompt.end(), end) : prompt.end();
        if (tool_end == prompt.end()) {
            return result;
        }
        const int from_call = static_cast<int>(prompt.end() - call_first);
        if (from_call <= chunk / 2) {
            result.tail = from_call;
        }
        const auto archive_end = prompt.end() - result.tail;
        const auto request_end = end != LLAMA_TOKEN_NULL
            ? std::find(request_first, tool_first, end) : tool_first;
        if (request_end != tool_first && request_end < archive_end && request_end + 1 - request_first <= limit / 2) {
            result.prefix.insert(result.prefix.end(), request_first, request_end + 1);
        }
        if (call_first < archive_end && tool_end < archive_end &&
                tool_end + 1 - call_first <= limit - static_cast<int>(result.prefix.size())) {
            result.prefix.insert(result.prefix.end(), call_first, tool_end + 1);
        }
        return result;
    }

    // Generalized turn-state preservation for ChatML, Llama-3, and Gemma templates.
    const auto piece = [&](llama_token tok) {
        char bytes[256];
        const int size = llama_token_to_piece(vocab, tok, bytes, sizeof(bytes), 0, false);
        return size > 0 ? std::string(bytes, size) : std::string{};
    };
    const auto trim_role = [](std::string_view text) {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
            text.remove_prefix(1);
        }
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        return text;
    };
    struct Turn {
        int start;
        int end;
        std::string role;
    };
    std::vector<Turn> turns;
    // "<start>role\n" headers (ChatML, Gemma) and the two-token Llama-3
    // "<start>role<mid>" header share one forward scan. A non-empty mid
    // selects the Llama-3 header style.
    const auto collect_turns = [&](std::string_view start_text, std::string_view end_text,
                                   std::string_view mid_text) {
        const auto start_tok = boundary(start_text);
        if (start_tok == LLAMA_TOKEN_NULL) return false;
        const auto end_tok = boundary(end_text);
        const auto mid_tok = mid_text.empty() ? LLAMA_TOKEN_NULL : boundary(mid_text);
        if (!mid_text.empty() && mid_tok == LLAMA_TOKEN_NULL) return false;
        const size_t before = turns.size();
        for (int i = 0; i < length; ++i) {
            if (prompt[i] != start_tok) continue;
            std::string role;
            int body = i + 1;
            if (mid_text.empty()) {
                std::string header;
                for (int j = i + 1; j < length && header.size() < 24; ++j) {
                    if (llama_vocab_is_control(vocab, prompt[j])) break;
                    header += piece(prompt[j]);
                    const auto nl = header.find('\n');
                    if (nl != std::string::npos) {
                        role = std::string(trim_role(std::string_view(header.data(), nl)));
                        break;
                    }
                }
                if (role.empty()) continue;
            } else {
                int header_end = -1;
                for (int j = i + 1; j < std::min(length, i + 16); ++j) {
                    if (prompt[j] == mid_tok) {
                        header_end = j;
                        break;
                    }
                    if (llama_vocab_is_control(vocab, prompt[j])) break;
                    role += piece(prompt[j]);
                }
                if (header_end < 0) continue;
                role = std::string(trim_role(role));
                body = header_end + 1;
            }
            int stop = length;
            for (int k = body; k < length; ++k) {
                if (end_tok != LLAMA_TOKEN_NULL && prompt[k] == end_tok) {
                    stop = k + 1;
                    break;
                }
                if (prompt[k] == start_tok) {
                    stop = k;
                    break;
                }
            }
            turns.push_back({i, stop, std::move(role)});
        }
        return turns.size() > before;
    };

    struct TurnTemplate { const char *start, *end, *mid; };
    static constexpr TurnTemplate turn_templates[] = {
        {"<|im_start|>", "<|im_end|>", ""},
        {"<|start_header_id|>", "<|eot_id|>", "<|end_header_id|>"},
        {"<start_of_turn>", "<end_of_turn>", ""},
    };
    bool have_turns = false;
    for (const auto & tmpl : turn_templates) {
        if (collect_turns(tmpl.start, tmpl.end, tmpl.mid)) {
            have_turns = true;
            break;
        }
    }
    if (!have_turns) {
        return result;
    }
    int user_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i >= 0; --i) {
        if (turns[i].role == "user") {
            user_idx = i;
            break;
        }
    }
    if (user_idx < 0) {
        return result;
    }
    int tool_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i > user_idx; --i) {
        if (turns[i].role == "tool" || turns[i].role == "ipython") {
            tool_idx = i;
            break;
        }
    }
    if (tool_idx < 0) {
        const int from_request = length - turns[user_idx].start;
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
        }
        return result;
    }
    int call_start = turns[tool_idx].start;
    for (int i = tool_idx - 1; i > user_idx; --i) {
        if (turns[i].role == "assistant" || turns[i].role == "model") {
            call_start = turns[i].start;
            break;
        }
    }
    const int tool_end = turns[tool_idx].end;
    const int from_call = length - call_start;
    if (from_call <= chunk / 2) {
        result.tail = from_call;
    }
    const int archive_end = length - result.tail;
    const auto & req = turns[user_idx];
    if (req.end <= turns[tool_idx].start && req.end <= archive_end && req.end - req.start <= limit / 2) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + req.start, prompt.begin() + req.end);
    }
    if (call_start < archive_end && tool_end <= archive_end &&
        tool_end - call_start <= limit - static_cast<int>(result.prefix.size())) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + call_start, prompt.begin() + tool_end);
    }
    return result;
}

static void scale_probs(std::vector<double> & probs, double sum) {
    const double inv = 1.0 / sum;
    for (double & p : probs) {
        p *= inv;
    }
}

static void softmax_top_p_into(const float * logits, int n, float temperature, float top_p,
                               std::vector<double> & probs, std::vector<size_t> & order) {
    require(n > 0 && temperature > 0.0f && top_p > 0.0f && top_p <= 1.0f,
            "invalid stochastic sampling distribution parameters");
    // The order buffer doubles as the index workspace below; filling it here
    // removes a separate pass over the vocabulary.
    order.resize(static_cast<size_t>(n));
    // Manual peak scan (identical to max_element: first maximum wins) that
    // also counts peak occurrences for the fast path below.
    float peak = logits[0];
    int peak_at = 0, peak_count = 1;
    order[0] = 0;
    for (int i = 1; i < n; ++i) {
        order[static_cast<size_t>(i)] = static_cast<size_t>(i);
        if (logits[i] > peak) {
            peak = logits[i];
            peak_at = i;
            peak_count = 1;
        } else if (logits[i] == peak) {
            ++peak_count;
        }
    }
    require(std::isfinite(peak), "model returned a non-finite logit");
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    // Single pass: zero-fill and exponentials together instead of assign+loop.
    probs.resize(static_cast<size_t>(n));
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(logits[i])) {
            const double weight = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
            probs[i] = weight;
            sum += weight;
        } else {
            probs[i] = 0.0;
        }
    }
    require(std::isfinite(sum) && sum > 0.0, "invalid softmax normalizer");
    scale_probs(probs, sum);
    if (top_p >= 1.0f) {
        return;
    }
    if (peak_count == 1 && probs[peak_at] >= static_cast<double>(top_p)) {
        // The unique peak already covers top_p: any descending order puts it
        // first and stops the cutoff at 1, so skip the sort entirely.
        std::fill(probs.begin(), probs.begin() + peak_at, 0.0);
        std::fill(probs.begin() + peak_at + 1, probs.end(), 0.0);
        const double inv_kept = 1.0 / probs[peak_at];
        probs[peak_at] *= inv_kept;
        return;
    }
    {
        const auto rank_desc = [&](size_t a, size_t b) { return probs[a] > probs[b]; };
        const auto finish = [&](size_t cutoff, double kept_sum) {
            for (size_t i = cutoff; i < order.size(); ++i) {
                probs[order[i]] = 0.0;
            }
            const double inv_kept = 1.0 / kept_sum;
            for (size_t i = 0; i < cutoff; ++i) {
                probs[order[i]] *= inv_kept;
            }
        };
        const auto full_cutoff = [&]() {
            std::sort(order.begin(), order.end(), rank_desc);
            double full_sum = 0.0;
            size_t full_at = 0;
            for (; full_at < order.size(); ++full_at) {
                full_sum += probs[order[full_at]];
                if (full_sum >= static_cast<double>(top_p)) {
                    ++full_at;
                    break;
                }
            }
            finish(full_at, full_sum);
        };
        // Fast path: the kept set is usually tiny (single-digit median), so a
        // small partial selection replaces the full 150k+ sort. The sorted
        // value sequence is unique, so the result is bit-identical whenever
        // the kept set is unambiguous; a boundary tie falls back to the exact
        // full sort instead. Probe count is fixed: narrower-first cascades do
        // not help because selection cost is dominated by the O(n) scan, not
        // the heap depth (measured: cascading 8->256 ran ~2% slower).
        static constexpr size_t probe = 256;
        if (order.size() <= probe) {
            full_cutoff();
            return;
        }
        // Hopeless rows (flat distributions, typically untrained draft heads)
        // provably cannot cover top_p within the probe: even the top `probe`
        // values sum to at most probe * peak < top_p. Skipping the doomed
        // partial selection is output-identical (the fallback below is the
        // exact legacy path either way).
        if (static_cast<double>(probe) * probs[static_cast<size_t>(peak_at)] <
            static_cast<double>(top_p)) {
            full_cutoff();
            return;
        }
        std::partial_sort(order.begin(), order.begin() + probe, order.end(), rank_desc);
        double kept_sum = 0.0;
        size_t cutoff = 0;
        for (; cutoff < probe; ++cutoff) {
            kept_sum += probs[order[cutoff]];
            if (kept_sum >= static_cast<double>(top_p)) {
                ++cutoff;
                break;
            }
        }
        if (cutoff == probe) {
            full_cutoff();
            return;
        }
        // order[cutoff] lies inside the sorted prefix, so it is the true next
        // value; a strict gap means no tie straddles the boundary.
        if (!(probs[order[cutoff - 1]] > probs[order[cutoff]])) {
            full_cutoff();
            return;
        }
        finish(cutoff, kept_sum);
    }
}

static llama_token sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cumulative = 0.0;
    llama_token fallback = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            fallback = static_cast<llama_token>(i);
            cumulative += probs[i];
            if (u < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

static llama_token sample_residual(const std::vector<double> & target,
                                   const std::vector<double> & draft,
                                   std::mt19937_64 & rng,
                                   std::vector<double> & scratch) {
    // Single pass: zero-fill and differences together instead of assign+loop.
    scratch.resize(target.size());
    std::vector<double> & residual = scratch;
    double sum = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double diff = target[i] - draft[i];
        if (diff > 0.0) {
            residual[i] = diff;
            sum += diff;
        } else {
            residual[i] = 0.0;
        }
    }
    if (!(sum > 0.0)) {
        return sample_categorical(target, rng);
    }
    scale_probs(residual, sum);
    return sample_categorical(residual, rng);
}

// Runs body(j) for j in [0, count) spread over a few threads. Rows read shared
// inputs and write disjoint outputs, so the result does not depend on thread
// scheduling; every RNG draw stays in the sequential phase that follows, which
// keeps the sampling stream bit-identical to the sequential version. Worker
// errors are rethrown on the calling thread after joining.
template <typename Body>
static void parallel_rows(int count, Body && body) {
    static constexpr int workers = 4;
    if (count <= 1) {
        if (count == 1) body(0);
        return;
    }
    const int parts = std::min(count, workers);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(parts - 1));
    std::vector<std::exception_ptr> failures(static_cast<size_t>(parts));
    for (int w = 1; w < parts; ++w) {
        threads.emplace_back([&, w] {
            try {
                for (int j = w; j < count; j += parts) body(j);
            } catch (...) {
                failures[static_cast<size_t>(w)] = std::current_exception();
            }
        });
    }
    try {
        for (int j = 0; j < count; j += parts) body(j);
    } catch (...) {
        failures[0] = std::current_exception();
    }
    for (auto & thread : threads) thread.join();
    for (const auto & failure : failures) {
        if (failure) std::rethrow_exception(failure);
    }
}

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr,
                    SamplingParams sampling = {}, RenderedUserSpan rendered = {}) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int chunk = hierarchy.chunk;
    const int length = static_cast<int>(prompt.size());
    const auto * vocab = llama_model_get_vocab(model);
    const int ordinary_tail = hierarchy.prompt_tail > 0 ? (length < chunk ? length : hierarchy.prompt_tail)
                                                         : length % chunk;
    const auto tools = photon_tool_prefix(vocab, prompt, length - ordinary_tail, hierarchy.tool_context_tokens);
    const auto turn = photon_turn_state(vocab, prompt, ordinary_tail, chunk,
                                        tools.empty() ? 0 : hierarchy.active_turn_tokens);
    const int tail = turn.tail;
    const int archive = length - tail;
    const int partial = archive % chunk;
    const int complete = (archive + chunk - 1) / chunk;
    // A short prompt can enter compressed mode while the answer is being written.
    // Its first archived block then has the same alignment as a fresh prefill.
    const int transition_tail = complete == 0 && tail + budget >= chunk ? hierarchy.prompt_tail : 0;
    const int rolling_tail = tools.empty() ? hierarchy.prompt_tail : 0;
    // Both sessions request only the last output row, including during batched prefill.
    Session coarse(model, std::max(1, complete + (tail + budget + transition_tail) / chunk), threads, true, 1);
    const int legacy_bound = chunk + hierarchy.prefix + hierarchy.retrieval_tokens
                             + hierarchy.tool_context_tokens + hierarchy.active_turn_tokens;
    const int instruction_budget = rolling_tail ? std::max(rolling_tail, chunk / 2) : 0;
    const int bound = std::max(legacy_bound, chunk + rolling_tail + hierarchy.prefix +
                                          instruction_budget + 16 + 4 * hierarchy.retrieval_tokens);
    const bool use_mtp = hierarchy.has_mtp() && !teacher && (sampler == nullptr || sampling.temperature > 0.0f);
    Session local(model, bound, threads, use_mtp,
                  use_mtp ? static_cast<uint32_t>(hierarchy.mtp_steps + 1) : 1,
                  use_mtp ? hierarchy.mtp_steps : 0);
    const auto before_prefill = Clock::now();
    ResponsePrefix response(std::move(starts));
    PromptRecall recall(vocab, prompt, tools.empty() ? hierarchy.retrieval_tokens : 0, rendered);
    const int instruction_start = instruction_budget ? recall.last_instruction_start(instruction_budget) : length;
    const auto user_header = recall.user_header_range();
    const int user_hdr_begin = user_header.first;
    const int user_hdr_end = user_header.second;
    const bool use_latent_prefix = hierarchy.has_learned_converter() || teacher != nullptr;
    int archived = archive;
    int copied = 0;
    const auto apply_parent = [&]() {
        local.reset();
        if (!tools.empty()) {
            local.append(tools.data(), tools.size());
        }
        if (use_latent_prefix) {
            const auto prefix_latents = hierarchy.condition(coarse.hidden());
            const bool non_zero_prefix = std::any_of(prefix_latents.begin(), prefix_latents.end(),
                [](const std::vector<float> & row) {
                    return std::any_of(row.begin(), row.end(), [](float v) { return v != 0.0f; });
                });
            if (non_zero_prefix) {
                local.prefill_latents(prefix_latents, true, use_mtp);
            }
        }
        if (!turn.prefix.empty()) {
            local.append(turn.prefix.data(), turn.prefix.size());
        }
        const int hdr_stop = std::min(user_hdr_end, archived);
        if (hdr_stop > user_hdr_begin) {
            local.append(prompt.data() + user_hdr_begin, hdr_stop - user_hdr_begin);
        }
        const int search_end = std::min(archived, instruction_start);
        const auto recovered = recall.retrieve_records(search_end);
        if (!recovered.empty()) {
            local.append(recovered.data(), recovered.size());
        }
        const int inst_copy_start = std::max(instruction_start, user_hdr_end);
        if (archived > inst_copy_start) {
            local.append(prompt.data() + inst_copy_start, archived - inst_copy_start);
        }
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };

    std::vector<std::vector<float>> latents;
    constexpr int prefill_batch = 128;
    for (int offset = 0, i = 0; offset < archive; ++i) {
        const int count = (i == 0 && partial) ? partial : chunk;
        latents.push_back(hierarchy.summarize(weights, prompt.data() + offset, count));
        offset += count;
        if (i + 1 == complete || latents.size() == prefill_batch) {
            coarse.prefill_latents(latents, i + 1 == complete);
            latents.clear();
        }
    }
    if (complete > 0) {
        apply_parent();
    }
    // The first chunk has no preceding context. It starts directly from the
    // original token embeddings. Later chunks receive only P(prefix) and
    // their own tokens, including during generation.
    std::vector<llama_token> current(prompt.begin() + archive, prompt.end());
    if (!current.empty()) {
        local.append(current.data(), current.size());
    }
    local.synchronize();
    const auto prefilled = Clock::now();
    const auto maybe_rollover = [&]() -> bool {
        const bool first_transition = coarse.position == 0;
        if (static_cast<int>(current.size()) != chunk + (first_transition ? 0 : rolling_tail)) return false;
        const int consumed = first_transition ? chunk - transition_tail : chunk;
        coarse.step(hierarchy.summarize(weights, current.data(), consumed));
        current.erase(current.begin(), current.begin() + consumed);
        archived = std::min(length, archived + consumed);
        apply_parent();
        if (!current.empty()) {
            local.append(current.data(), static_cast<int>(current.size()));
        }
        return true;
    };
    std::vector<llama_token> tokens;
    bool in_text = true;
    bool stopped = false;
    double teacher_nll = 0;
    int local_peak = local.position;
    int mtp_drafted = 0;
    int mtp_accepted = 0;
    int mtp_verify_batches = 0;
    auto sampled_first = started, sampled_last = started;
    if (!use_mtp) {
        for (int i = 0; i < budget; ++i) {
            const auto vocabulary = llama_vocab_n_tokens(vocab);
            llama_token token;
            if (teacher) {
                token = teacher->at(i);
                const auto logits = local.logits(vocabulary);
                require(token >= 0 && token < vocabulary, "invalid teacher token");
                const double peak = *std::max_element(logits.begin(), logits.end());
                const double mass = std::accumulate(logits.begin(), logits.end(), 0.0,
                    [peak](double sum, float logit) { return sum + std::exp(double(logit) - peak); });
                teacher_nll += peak + std::log(mass) - logits[token];
            } else {
                token = response.sample(local, sampler, vocabulary);
            }
            sampled_last = Clock::now();
            if (!i) {
                sampled_first = sampled_last;
            }
            tokens.push_back(token);
            if (!teacher && (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens)))) {
                stopped = true;
                break;
            }
            if (i + 1 == budget) {
                break;
            }
            current.push_back(token);
            if (!maybe_rollover()) {
                local.step(token);
            }
            local_peak = std::max(local_peak, static_cast<int>(local.position));
        }
    } else {
        const int vocabulary = llama_vocab_n_tokens(vocab);
        const bool stochastic = sampling.temperature > 0.0f;
        std::mt19937_64 rng(sampling.seed);
        // Reused across MTP rounds: target softmax output for one row,
        // residual scratch for the stochastic accept path, and owned
        // draft distributions (kept across each round's draft/verify loops).
        std::vector<double> prob_scratch, residual_scratch;
        std::vector<size_t> order_scratch;
        std::vector<std::vector<double>> draft_probs;
        // Owned target distributions, one per verify row: lets the accept
        // phase softmax rows in parallel while the tests stay sequential.
        std::vector<std::vector<double>> target_probs;
        // Backend row pointers for the current verify batch: hoisted once per
        // round so no backend call happens inside the parallel section.
        std::vector<const float *> target_rows;
        // Filler verify batch (pending token repeated): reused across rounds,
        // resized only when k grows. Same for the true-round token buffer.
        std::vector<llama_token> filler_tokens;
        std::vector<llama_token> verify_tokens;
        const auto sample_next = [&]() -> llama_token {
            if (response.active()) {
                return response.sample(local, sampler, vocabulary);
            }
            if (stochastic) {
                softmax_top_p_into(local.logits(vocabulary).data(), vocabulary,
                                   sampling.temperature, sampling.top_p, prob_scratch, order_scratch);
                return sample_categorical(prob_scratch, rng);
            }
            return local.sample(nullptr, vocabulary, {});
        };
        llama_token token = sample_next();
        std::vector<float> pending_hidden = local.hidden();
        sampled_first = sampled_last = Clock::now();
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
            stopped = true;
        }
        while (!stopped && static_cast<int>(tokens.size()) < budget) {
            current.push_back(token);
            if (maybe_rollover()) {
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }
            const int remaining_budget = budget - static_cast<int>(tokens.size());
            const int threshold = chunk + (coarse.position == 0 ? 0 : rolling_tail);
            const int room_before_rollover = threshold - 1 - static_cast<int>(current.size());
            const int room_in_bound = bound - static_cast<int>(local.position) - 1;
            const int k = response.active()
                ? 0
                : std::min({hierarchy.mtp_steps, remaining_budget - 1, room_before_rollover, room_in_bound});
            if (k <= 0) {
                local.step(token);
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }

            // Greedy filler fast path: row 0 of any same-shaped verify batch
            // is bit-identical by causality (same context, token and
            // positions, same kernels), so a filler batch of the pending token
            // repeated decides the round without the CPU draft projection
            // behind it. A filler match (the model repeating the pending
            // token) is the only case whose later rows could differ, so it
            // falls back to a true draft round below; all-reject rounds emit
            // exactly the true chain's next token. Greedy decoding uses no
            // RNG, so output is identical by construction. NOTE: the filler
            // batch must keep the same (k+1)-row shape; a single-row batch
            // runs different kernels whose low-order rounding flips argmax
            // on near ties (measured: early stop at 139 vs 256 tokens).
            if (!stochastic && !response.active()) {
                const llama_pos filler_base = local.position;
                filler_tokens.assign(static_cast<size_t>(k) + 1, token);
                const llama_token filler_first =
                    local.verify_first_argmax(filler_tokens.data(), k + 1, vocabulary);
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                ++mtp_verify_batches;
                mtp_drafted += k;
                if (filler_first != token) {
                    const llama_token verified_tok = filler_first;
                    sampled_last = Clock::now();
                    tokens.push_back(verified_tok);
                    if (boundary.ends(vocab, verified_tok, in_text) || (observe && !observe(tokens))) {
                        stopped = true;
                        break;
                    }
                    pending_hidden = local.hidden(0);
                    const llama_pos keep_pos = filler_base + 1;
                    if (!local.truncate(keep_pos)) {
                        if (coarse.position > 0) {
                            apply_parent();
                        } else {
                            local.reset();
                        }
                        if (!current.empty()) {
                            local.append(current.data(), static_cast<int>(current.size()));
                        }
                    }
                    token = verified_tok;
                    continue;
                }
                if (!local.truncate(filler_base)) {
                    if (coarse.position > 0) {
                        apply_parent();
                    } else {
                        local.reset();
                    }
                    if (!current.empty()) {
                        local.append(current.data(), static_cast<int>(current.size()));
                    }
                }
                // Fall through to the true draft round below.
            }

            const auto draft_hiddens = hierarchy.predict_mtp(
                pending_hidden, weights.normalized_embedding(token), k);
            // Draft rows are consumed once: greedy needs only argmax per row,
            // stochastic keeps owned distributions for the accept test.
            const float * draft_flat = weights.run_projection(draft_hiddens, k, vocabulary, threads);
            verify_tokens.clear();
            verify_tokens.reserve(static_cast<size_t>(k) + 1);
            verify_tokens.push_back(token);
            if (stochastic && draft_probs.size() < static_cast<size_t>(k)) {
                draft_probs.resize(k);
            }
            if (stochastic) {
                // Rows are independent: softmax them in parallel, then draw in
                // row order so the RNG stream matches the sequential version.
                // Without a sort cutoff (top_p >= 1) the body is purely
                // memory-bound, so threading only adds spawn overhead.
                if (sampling.top_p >= 1.0f) {
                    for (int j = 0; j < k; ++j) {
                        softmax_top_p_into(draft_flat + static_cast<size_t>(j) * vocabulary, vocabulary,
                                           sampling.temperature, sampling.top_p,
                                           draft_probs[static_cast<size_t>(j)], order_scratch);
                    }
                } else {
                    parallel_rows(k, [&](int j) {
                        thread_local std::vector<size_t> local_order;
                        softmax_top_p_into(draft_flat + static_cast<size_t>(j) * vocabulary, vocabulary,
                                           sampling.temperature, sampling.top_p,
                                           draft_probs[static_cast<size_t>(j)], local_order);
                    });
                }
                for (int j = 0; j < k; ++j) {
                    verify_tokens.push_back(sample_categorical(draft_probs[static_cast<size_t>(j)], rng));
                }
            } else {
                for (int j = 0; j < k; ++j) {
                    const float * row = draft_flat + static_cast<size_t>(j) * vocabulary;
                    const auto best = std::max_element(row, row + vocabulary);
                    require(std::isfinite(*best), "model returned a non-finite logit");
                    verify_tokens.push_back(static_cast<llama_token>(best - row));
                }
            }

            const llama_pos pos_before = local.position;
            // Greedy verification needs only argmax per row; stochastic reads
            // the backend rows directly with no copy: pointers are consumed in
            // the softmax phase below, before any further evaluation.
            const auto target_argmax = stochastic ? std::vector<llama_token>()
                : local.verify_argmax(verify_tokens.data(), k + 1, vocabulary);
            if (stochastic) {
                local.append_draft(verify_tokens.data(), k + 1);
                if (target_rows.size() < static_cast<size_t>(k) + 1) {
                    target_rows.resize(static_cast<size_t>(k) + 1);
                }
                for (int j = 0; j < k + 1; ++j) {
                    target_rows[static_cast<size_t>(j)] = local.verify_row(j);
                }
            }
            if (stochastic && target_probs.size() < static_cast<size_t>(k) + 1) {
                target_probs.resize(static_cast<size_t>(k) + 1);
            }
            // Deferred target softmax: each row is a pure function of the
            // already-evaluated batch, so computing rows on demand in accept
            // order yields bit-identical distributions while skipping every
            // row past the first rejection. The RNG stream is untouched (draws
            // still happen in the accept loop below, in the same order), and
            // no batch shape changes, so greedy and stochastic outputs are
            // unchanged. On low-acceptance workloads almost every round stops
            // at row 0, avoiding ~k/(k+1) of the target exp evaluations.
            int target_done = 0;
            const auto ensure_target = [&](int j) {
                while (target_done <= j) {
                    softmax_top_p_into(target_rows[static_cast<size_t>(target_done)], vocabulary,
                                       sampling.temperature, sampling.top_p,
                                       target_probs[static_cast<size_t>(target_done)], order_scratch);
                    ++target_done;
                }
            };
            local_peak = std::max(local_peak, static_cast<int>(local.position));
            ++mtp_verify_batches;
            mtp_drafted += k;

            int accepted = 0;
            bool rejected = false;
            llama_token next_token = LLAMA_TOKEN_NULL;
            int next_hidden_index = k;
            for (int j = 0; j < k; ++j) {
                const llama_token draft_tok = verify_tokens[j + 1];
                llama_token verified_tok = LLAMA_TOKEN_NULL;
                bool match = false;
                if (stochastic) {
                    ensure_target(j);
                    const std::vector<double> & p = target_probs[static_cast<size_t>(j)];
                    const auto & q = draft_probs[j];
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (q[draft_tok] > 0.0 && u * q[draft_tok] <= p[draft_tok]) {
                        verified_tok = draft_tok;
                        match = true;
                    } else {
                        verified_tok = sample_residual(p, q, rng, residual_scratch);
                        match = false;
                    }
                } else {
                    verified_tok = target_argmax[j];
                    match = (verified_tok == draft_tok);
                }
                sampled_last = Clock::now();
                tokens.push_back(verified_tok);
                if (match) {
                    ++accepted;
                    ++mtp_accepted;
                }
                if (boundary.ends(vocab, verified_tok, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                if (match) {
                    current.push_back(verified_tok);
                } else {
                    rejected = true;
                    next_token = verified_tok;
                    next_hidden_index = j;
                    break;
                }
            }
            if (stopped) {
                break;
            }
            if (rejected) {
                pending_hidden = local.hidden(next_hidden_index);
                const llama_pos keep_pos = pos_before + accepted + 1;
                if (!local.truncate(keep_pos)) {
                    if (coarse.position > 0) {
                        apply_parent();
                    } else {
                        local.reset();
                    }
                    if (!current.empty()) {
                        local.append(current.data(), static_cast<int>(current.size()));
                    }
                }
                token = next_token;
            } else {
                if (stochastic) {
                    ensure_target(k);
                    next_token = sample_categorical(target_probs[static_cast<size_t>(k)], rng);
                } else {
                    next_token = target_argmax[k];
                }
                sampled_last = Clock::now();
                tokens.push_back(next_token);
                if (boundary.ends(vocab, next_token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                pending_hidden = local.hidden(k);
                token = next_token;
            }
        }
    }
    require(local_peak <= bound, "PHOTON local span exceeded its configured bound");
    json result = {{"mode", "hiergen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped}, {"prefill_chunks", complete},
            {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"copied_archive_tokens", copied}, {"tool_context_tokens", tools.size()},
            {"active_turn_tokens", turn.prefix.size()}};
    if (use_mtp) {
        result["mtp_drafted"] = mtp_drafted;
        result["mtp_accepted"] = mtp_accepted;
        result["mtp_verify_batches"] = mtp_verify_batches;
    }
    if (rendered.end > rendered.begin)
        result["rendered_user_span_tokens"] = rendered.end - rendered.begin;
    if (teacher) result["teacher_nll"] = teacher_nll;
    return result;
}
