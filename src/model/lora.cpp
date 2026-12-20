#include "basalt/model/lora.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>

namespace basalt::model {
namespace fs = std::filesystem;

bool valid_lora_name(std::string_view name) {
    if (name.empty() || name.size() > 64) return false;
    for (char c : name) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool parse_lora_spec(std::string_view spec, std::string& name, std::string& path, std::string& err) {
    const size_t eq = spec.find('=');
    if (eq == std::string_view::npos) { err = "lora spec must be <name>=<path>"; return false; }
    name = std::string(spec.substr(0, eq));
    path = std::string(spec.substr(eq + 1));
    if (!valid_lora_name(name)) { err = "invalid lora name '" + name + "'"; return false; }
    if (path.empty()) { err = "lora spec for '" + name + "' has empty path"; return false; }
    return true;
}

namespace {

// Minimal JSON sufficient for adapter_config.json and safetensors headers.
struct JVal {
    enum class Type { Null, Bool, Int, Float, String, Array, Object } type = Type::Null;
    bool b = false;
    int64_t i = 0;
    double f = 0;
    std::string s;
    std::vector<JVal> items;
    std::map<std::string, JVal> members;
    const JVal* get(const std::string& k) const {
        if (type != Type::Object) return nullptr;
        auto it = members.find(k);
        return it == members.end() ? nullptr : &it->second;
    }
    bool is_num() const { return type == Type::Int || type == Type::Float; }
    double num() const { return type == Type::Float ? f : static_cast<double>(i); }
};

struct JsonParser {
    const char* p; const char* end; std::string& err;
    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool expect(char c) { ws(); if (p < end && *p == c) { ++p; return true; } err = "expected JSON"; return false; }
    bool parse_value(JVal& v) {
        ws();
        if (p >= end) { err = "unexpected end of JSON"; return false; }
        switch (*p) {
            case '{': {
                ++p; v.type = JVal::Type::Object; ws();
                if (p < end && *p == '}') { ++p; return true; }
                while (true) {
                    JVal key; if (!parse_value(key) || key.type != JVal::Type::String) { err = "bad JSON object key"; return false; }
                    if (!expect(':')) return false;
                    JVal val; if (!parse_value(val)) return false;
                    v.members.emplace(std::move(key.s), std::move(val));
                    ws(); if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; return true; }
                    err = "expected ',' or '}' in JSON object"; return false;
                }
            }
            case '[': {
                ++p; v.type = JVal::Type::Array; ws();
                if (p < end && *p == ']') { ++p; return true; }
                while (true) {
                    JVal val; if (!parse_value(val)) return false;
                    v.items.push_back(std::move(val));
                    ws(); if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == ']') { ++p; return true; }
                    err = "expected ',' or ']' in JSON array"; return false;
                }
            }
            case '"': {
                ++p; v.type = JVal::Type::String;
                while (p < end && *p != '"') {
                    if (*p == '\\' && p + 1 < end) {
                        ++p;
                        switch (*p) {
                            case 'n': v.s += '\n'; break; case 't': v.s += '\t'; break;
                            case 'r': v.s += '\r'; break; case 'b': v.s += '\b'; break;
                            case 'f': v.s += '\f'; break; case 'u': {
                                // Only ASCII escapes occur in these headers; skip 4 hex digits.
                                if (p + 4 >= end) { err = "bad \\u escape"; return false; }
                                unsigned cp = 0;
                                for (int k = 1; k <= 4; ++k) { const char h = p[k]; cp <<= 4;
                                    cp |= (h >= '0' && h <= '9') ? unsigned(h - '0') : (h >= 'a' && h <= 'f') ? unsigned(h - 'a' + 10)
                                                                                                            : (h >= 'A' && h <= 'F') ? unsigned(h - 'A' + 10) : 0u; }
                                if (cp < 0x80) v.s += static_cast<char>(cp);
                                else if (cp < 0x800) { v.s += static_cast<char>(0xC0 | (cp >> 6)); v.s += static_cast<char>(0x80 | (cp & 0x3F)); }
                                else { v.s += static_cast<char>(0xE0 | (cp >> 12)); v.s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); v.s += static_cast<char>(0x80 | (cp & 0x3F)); }
                                p += 4; break;
                            }
                            default: v.s += *p; break;
                        }
                    } else v.s += *p;
                    ++p;
                }
                if (p >= end) { err = "unterminated JSON string"; return false; }
                ++p; return true;
            }
            case 't': if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; v.type = JVal::Type::Bool; v.b = true; return true; } break;
            case 'f': if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; v.type = JVal::Type::Bool; v.b = false; return true; } break;
            case 'n': if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; return true; } break;
            default: {
                const char* start = p;
                while (p < end && (std::isdigit(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E')) ++p;
                if (p == start) { err = "bad JSON value"; return false; }
                const std::string tok(start, p - start);
                try {
                    if (tok.find_first_of(".eE") == std::string::npos) { v.type = JVal::Type::Int; v.i = std::stoll(tok); }
                    else { v.type = JVal::Type::Float; v.f = std::stod(tok); }
                } catch (...) { err = "bad JSON number"; return false; }
                return true;
            }
        }
        err = "bad JSON value"; return false;
    }
};

bool parse_json_text(const std::string& text, JVal& out, std::string& err) {
    JsonParser parser{text.data(), text.data() + text.size(), err};
    if (!parser.parse_value(out)) return false;
    parser.ws();
    if (parser.p != parser.end) { err = "trailing data after JSON"; return false; }
    return true;
}

bool read_file(const fs::path& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open " + path.string(); return false; }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) { err = "cannot size " + path.string(); return false; }
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    if (size > 0 && !in.read(reinterpret_cast<char*>(out.data()), size)) { err = "cannot read " + path.string(); return false; }
    return true;
}

uint16_t float_to_bf16(float value) {
    uint32_t bits = 0; std::memcpy(&bits, &value, 4);
    const uint32_t rounding_bias = ((bits >> 16) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    int32_t exp = static_cast<int32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { exp = 127 - 14; while (!(mant & 0x400u)) { mant <<= 1; --exp; } mant &= 0x3FFu; bits = sign | (static_cast<uint32_t>(exp) << 23) | (mant << 13); }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out; std::memcpy(&out, &bits, 4); return out;
}

std::vector<std::string> split_dots(std::string_view s) {
    std::vector<std::string> parts; size_t pos = 0;
    while (true) { const size_t dot = s.find('.', pos); parts.emplace_back(s.substr(pos, dot == std::string_view::npos ? std::string_view::npos : dot - pos)); if (dot == std::string_view::npos) break; pos = dot + 1; }
    return parts;
}

bool parse_layer_index(const std::string& s, int& out) {
    if (s.empty()) return false;
    long v = 0;
    for (char c : s) { if (c < '0' || c > '9') return false; v = v * 10 + (c - '0'); if (v > 1000000) return false; }
    out = static_cast<int>(v); return true;
}

}  // namespace

bool load_peft_lora(const std::string& name, const std::string& path, int n_layers,
                    const std::array<std::pair<int64_t, int64_t>, (size_t) LoraTarget::Count>& expected_dims,
                    LoraAdapter& out, std::string& err) {
    if (!valid_lora_name(name)) { err = "invalid lora name '" + name + "'"; return false; }
    if (path.empty() || n_layers <= 0) { err = "invalid lora load request"; return false; }

    fs::path base = path;
    std::error_code ec;
    fs::path config_path, weights_path;
    if (fs::is_directory(base, ec)) {
        config_path = base / "adapter_config.json"; weights_path = base / "adapter_model.safetensors";
    } else {
        weights_path = base; config_path = base.parent_path() / "adapter_config.json";
        if (config_path.empty()) config_path = fs::path("adapter_config.json");
    }
    if (!fs::exists(config_path, ec)) { err = "missing " + config_path.string(); return false; }
    if (!fs::exists(weights_path, ec)) { err = "missing " + weights_path.string(); return false; }

    std::vector<uint8_t> config_bytes;
    if (!read_file(config_path, config_bytes, err)) return false;
    JVal cfg;
    if (!parse_json_text(std::string(reinterpret_cast<const char*>(config_bytes.data()), config_bytes.size()), cfg, err)) { err = config_path.string() + ": " + err; return false; }
    const JVal* rj = cfg.get("r");
    if (rj == nullptr || rj->type != JVal::Type::Int || rj->i <= 0 || rj->i > 16384) { err = "adapter_config.json: missing/invalid r"; return false; }
    const int rank = static_cast<int>(rj->i);
    double alpha = static_cast<double>(rank);
    if (const JVal* aj = cfg.get("lora_alpha")) {
        if (!aj->is_num() || !std::isfinite(aj->num())) { err = "adapter_config.json: invalid lora_alpha"; return false; }
        alpha = aj->num();
    }
    bool rslora = false;
    if (const JVal* uj = cfg.get("use_rslora")) {
        if (uj->type != JVal::Type::Bool) { err = "adapter_config.json: invalid use_rslora"; return false; }
        rslora = uj->b;
    }
    const float scale = static_cast<float>(rslora ? alpha / std::sqrt(static_cast<double>(rank)) : alpha / static_cast<double>(rank));

    std::vector<uint8_t> file;
    if (!read_file(weights_path, file, err)) return false;
    if (file.size() < 8) { err = weights_path.string() + ": truncated safetensors header"; return false; }
    uint64_t header_len = 0;
    std::memcpy(&header_len, file.data(), 8);
    if (header_len > (64u << 20) || 8 + header_len > file.size()) { err = weights_path.string() + ": invalid safetensors header length"; return false; }
    JVal header;
    if (!parse_json_text(std::string(reinterpret_cast<const char*>(file.data() + 8), static_cast<size_t>(header_len)), header, err)) { err = weights_path.string() + ": " + err; return false; }
    if (header.type != JVal::Type::Object) { err = "safetensors header is not an object"; return false; }
    const uint64_t payload_size = static_cast<uint64_t>(file.size() - 8 - header_len);
    const uint8_t* payload = file.data() + 8 + header_len;

    struct Pending { int rank = 0; std::vector<uint16_t> data; };
    // indexed [layer][target] -> A, B
    std::vector<std::array<std::pair<std::optional<Pending>, std::optional<Pending>>, (size_t) LoraTarget::Count>> pending(
        static_cast<size_t>(n_layers));
    int loaded_pairs = 0;

    for (const auto& [key, entry] : header.members) {
        if (key == "__metadata__") continue;
        const JVal* dtype_j = entry.get("dtype");
        const JVal* shape_j = entry.get("shape");
        const JVal* offsets_j = entry.get("data_offsets");
        if (dtype_j == nullptr || dtype_j->type != JVal::Type::String || shape_j == nullptr || shape_j->type != JVal::Type::Array ||
            offsets_j == nullptr || offsets_j->type != JVal::Type::Array || offsets_j->items.size() != 2)
            { err = "safetensors tensor '" + key + "': malformed entry"; return false; }
        int elem_bytes = 0;
        if (dtype_j->s == "BF16") elem_bytes = 2;
        else if (dtype_j->s == "F16") elem_bytes = 2;
        else if (dtype_j->s == "F32") elem_bytes = 4;
        else { err = "safetensors tensor '" + key + "': unsupported dtype '" + dtype_j->s + "'"; return false; }
        if (shape_j->items.size() != 2 || shape_j->items[0].type != JVal::Type::Int || shape_j->items[1].type != JVal::Type::Int ||
            shape_j->items[0].i < 0 || shape_j->items[1].i < 0) { err = "safetensors tensor '" + key + "': bad shape"; return false; }
        const uint64_t rows = static_cast<uint64_t>(shape_j->items[0].i);
        const uint64_t cols = static_cast<uint64_t>(shape_j->items[1].i);
        const JVal& b_j = offsets_j->items[0]; const JVal& e_j = offsets_j->items[1];
        if (b_j.type != JVal::Type::Int || e_j.type != JVal::Type::Int || b_j.i < 0 || e_j.i < 0) { err = "safetensors tensor '" + key + "': bad data_offsets"; return false; }
        const uint64_t begin = static_cast<uint64_t>(b_j.i);
        const uint64_t end = static_cast<uint64_t>(e_j.i);
        if (begin > end || end > payload_size) { err = "safetensors tensor '" + key + "': data_offsets out of bounds"; return false; }
        const uint64_t eb = static_cast<uint64_t>(elem_bytes);
        if (rows == 0 || cols == 0 || rows > payload_size / eb || cols > (payload_size / eb) / rows) { err = "safetensors tensor '" + key + "': byte size does not match shape"; return false; }
        if (end - begin != rows * cols * eb) { err = "safetensors tensor '" + key + "': byte size does not match shape"; return false; }

        std::string norm = key;
        while (true) {
            bool stripped = false;
            for (const char* prefix : {"base_model.model.", "model.", "language_model."}) {
                if (norm.rfind(prefix, 0) == 0) { norm.erase(0, std::strlen(prefix)); stripped = true; break; }
            }
            if (!stripped) break;
        }
        const auto parts = split_dots(norm);
        // layers.<L>.<a>.<b>.lora_<A|B>[.<adapter>].weight
        if (parts.size() < 6 || parts.size() > 7 || parts[0] != "layers" || parts.back() != "weight") { err = "unrecognized lora key '" + key + "'"; return false; }
        int layer = 0;
        if (!parse_layer_index(parts[1], layer)) { err = "unrecognized lora key '" + key + "'"; return false; }
        if (layer < 0 || layer >= n_layers) { err = "lora key '" + key + "': layer out of range"; return false; }
        LoraTarget target; bool is_a = false;
        if (parts[2] == "self_attn" && parts[3] == "q_proj") target = LoraTarget::QProj;
        else if (parts[2] == "self_attn" && parts[3] == "gate_proj") target = LoraTarget::AttnGateProj;
        else if (parts[2] == "self_attn" && parts[3] == "k_proj") target = LoraTarget::KProj;
        else if (parts[2] == "self_attn" && parts[3] == "v_proj") target = LoraTarget::VProj;
        else if (parts[2] == "self_attn" && parts[3] == "o_proj") target = LoraTarget::OProj;
        else if (parts[2] == "mlp" && parts[3] == "gate_proj") target = LoraTarget::MlpGateProj;
        else if (parts[2] == "mlp" && parts[3] == "up_proj") target = LoraTarget::MlpUpProj;
        else if (parts[2] == "mlp" && parts[3] == "down_proj") target = LoraTarget::MlpDownProj;
        else { err = "lora key '" + key + "': unknown module"; return false; }
        if (parts[4] == "lora_A") is_a = true;
        else if (parts[4] == "lora_B") is_a = false;
        else { err = "unrecognized lora key '" + key + "'"; return false; }
        if (parts.size() == 7 && parts[5].empty()) { err = "unrecognized lora key '" + key + "'"; return false; }

        const int64_t in_dim = expected_dims[static_cast<size_t>(target)].first;
        const int64_t out_dim = expected_dims[static_cast<size_t>(target)].second;
        if (is_a) {
            if (rows != static_cast<uint64_t>(rank) || cols != static_cast<uint64_t>(in_dim)) { err = "lora key '" + key + "': A shape must be [rank, in_dim]"; return false; }
        } else {
            if (rows != static_cast<uint64_t>(out_dim) || cols != static_cast<uint64_t>(rank)) { err = "lora key '" + key + "': B shape must be [out_dim, rank]"; return false; }
        }
        auto& slot = is_a ? pending[static_cast<size_t>(layer)][static_cast<size_t>(target)].first
                          : pending[static_cast<size_t>(layer)][static_cast<size_t>(target)].second;
        if (slot.has_value()) { err = "duplicate lora key '" + key + "'"; return false; }
        Pending p; p.rank = rank;
        const uint64_t count = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
        p.data.resize(static_cast<size_t>(count));
        for (uint64_t i = 0; i < count; ++i) {
            if (dtype_j->s == "BF16") { uint16_t v; std::memcpy(&v, payload + begin + i * 2, 2); p.data[static_cast<size_t>(i)] = v; }
            else if (dtype_j->s == "F16") { uint16_t h; std::memcpy(&h, payload + begin + i * 2, 2); p.data[static_cast<size_t>(i)] = float_to_bf16(half_to_float(h)); }
            else { float fv; std::memcpy(&fv, payload + begin + i * 4, 4); p.data[static_cast<size_t>(i)] = float_to_bf16(fv); }
        }
        slot = std::move(p);
    }

    out = LoraAdapter{};
    out.name = name;
    out.layers.resize(static_cast<size_t>(n_layers));
    int max_rank = 0; bool has_mlp = false;
    for (int layer = 0; layer < n_layers; ++layer) {
        for (size_t t = 0; t < static_cast<size_t>(LoraTarget::Count); ++t) {
            const auto& [a, b] = pending[static_cast<size_t>(layer)][t];
            if (!a && !b) continue;
            if (!a || !b) { err = "lora layer " + std::to_string(layer) + " target " + std::to_string(t) + ": missing A or B"; return false; }
            if (a->rank != b->rank || a->rank <= 0) { err = "lora layer " + std::to_string(layer) + " target " + std::to_string(t) + ": mismatched rank"; return false; }
            const int64_t in_dim = expected_dims[t].first, out_dim = expected_dims[t].second;
            if (static_cast<int64_t>(a->data.size()) != static_cast<int64_t>(a->rank) * in_dim ||
                static_cast<int64_t>(b->data.size()) != out_dim * static_cast<int64_t>(b->rank))
                { err = "lora layer " + std::to_string(layer) + " target " + std::to_string(t) + ": size mismatch"; return false; }
            auto& mat = out.layers[static_cast<size_t>(layer)].mats[t];
            mat.rank = a->rank; mat.in_dim = in_dim; mat.out_dim = out_dim; mat.scale = scale;
            mat.a_bf16 = a->data; mat.b_bf16 = b->data;
            ++loaded_pairs;
            max_rank = std::max(max_rank, a->rank);
            if (t == static_cast<size_t>(LoraTarget::MlpGateProj) || t == static_cast<size_t>(LoraTarget::MlpUpProj) ||
                t == static_cast<size_t>(LoraTarget::MlpDownProj)) has_mlp = true;
        }
    }
    if (loaded_pairs == 0) { err = "no lora A/B pairs found"; return false; }
    out.max_rank = max_rank;
    out.has_mlp = has_mlp;
    return true;
}

}  // namespace basalt::model
