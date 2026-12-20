#include "basalt/model/lora.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;
using namespace basalt::model;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static std::array<std::pair<int64_t, int64_t>, (size_t) LoraTarget::Count> dims() {
    std::array<std::pair<int64_t, int64_t>, (size_t) LoraTarget::Count> d{};
    d[(size_t) LoraTarget::QProj] = {4, 6};
    d[(size_t) LoraTarget::AttnGateProj] = {4, 6};
    d[(size_t) LoraTarget::KProj] = {4, 6};
    d[(size_t) LoraTarget::VProj] = {4, 6};
    d[(size_t) LoraTarget::OProj] = {6, 4};
    d[(size_t) LoraTarget::MlpGateProj] = {4, 8};
    d[(size_t) LoraTarget::MlpUpProj] = {4, 8};
    d[(size_t) LoraTarget::MlpDownProj] = {8, 4};
    return d;
}

struct TensorSpec { std::string key, dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };

static void write_file(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}
static void write_text(const fs::path& p, const std::string& text) { write_file(p, {text.begin(), text.end()}); }

static std::vector<uint8_t> bf16_bytes(std::initializer_list<uint16_t> vals) {
    std::vector<uint8_t> out; for (auto v : vals) { uint8_t b[2]; std::memcpy(b, &v, 2); out.insert(out.end(), b, b + 2); } return out;
}
static std::vector<uint8_t> f16_bytes(std::initializer_list<uint16_t> vals) { return bf16_bytes(vals); }
static std::vector<uint8_t> f32_bytes(std::initializer_list<float> vals) {
    std::vector<uint8_t> out; for (auto v : vals) { uint8_t b[4]; std::memcpy(b, &v, 4); out.insert(out.end(), b, b + 4); } return out;
}

static void write_adapter(const fs::path& dir, const std::string& config, const std::vector<TensorSpec>& tensors) {
    fs::create_directories(dir);
    write_text(dir / "adapter_config.json", config);
    std::string header = "{";
    uint64_t offset = 0;
    std::vector<uint8_t> payload;
    bool first = true;
    for (const auto& t : tensors) {
        if (!first) header += ',';
        first = false;
        header += "\"" + t.key + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) { if (i) header += ','; header += std::to_string(t.shape[i]); }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + t.bytes.size()) + "]}";
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        offset += t.bytes.size();
    }
    header += '}';
    std::vector<uint8_t> file(8, 0);
    const uint64_t hlen = header.size(); std::memcpy(file.data(), &hlen, 8);
    file.insert(file.end(), header.begin(), header.end());
    file.insert(file.end(), payload.begin(), payload.end());
    write_file(dir / "adapter_model.safetensors", file);
}

static std::vector<TensorSpec> q_pair(const std::string& prefix, const std::string& dtype, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    return {{prefix + "layers.0.self_attn.q_proj.lora_A.default.weight", dtype, {2, 4}, a},
            {prefix + "layers.0.self_attn.q_proj.lora_B.default.weight", dtype, {6, 2}, b}};
}


static void write_raw_adapter(const fs::path& dir, const std::string& config, const std::string& header, const std::vector<uint8_t>& payload) {
    fs::create_directories(dir);
    write_text(dir / "adapter_config.json", config);
    std::vector<uint8_t> file(8, 0); const uint64_t hlen = header.size(); std::memcpy(file.data(), &hlen, 8);
    file.insert(file.end(), header.begin(), header.end()); file.insert(file.end(), payload.begin(), payload.end());
    write_file(dir / "adapter_model.safetensors", file);
}

int main() {
    CHECK(valid_lora_name("foo")); CHECK(valid_lora_name("a-1._x")); CHECK(!valid_lora_name(""));
    CHECK(!valid_lora_name("bad name")); CHECK(!valid_lora_name("bad/name")); CHECK(!valid_lora_name(std::string(65, 'x')));
    std::string name, path, err;
    CHECK(parse_lora_spec("foo=/some/path", name, path, err) && name == "foo" && path == "/some/path");
    CHECK(parse_lora_spec("foo=a=b", name, path, err) && path == "a=b");
    CHECK(!parse_lora_spec("noequals", name, path, err));
    CHECK(!parse_lora_spec("bad name=/x", name, path, err));
    CHECK(!parse_lora_spec("foo=", name, path, err));

    const char* tmpdir = std::getenv("TMPDIR");
    fs::path root;
    if (tmpdir && *tmpdir) root = fs::path(tmpdir);
    else if (const char* home = std::getenv("HOME")) root = fs::path(home) / "var" / "tmp";
    else root = fs::path(".");
    fs::path base = root / ("basalt_lora_test_" + std::to_string(static_cast<long long>(getpid())));
    std::error_code ec; fs::remove_all(base, ec); fs::create_directories(base);
    struct Guard { fs::path p; ~Guard() { std::error_code e; fs::remove_all(p, e); } } guard{base};

    const auto d = dims();
    const std::string cfg_r2 = R"({"r":2,"lora_alpha":4,"use_rslora":false})";

    // BF16, default prefix, scale = 4/2 = 2
    {
        auto dir = base / "bf16";
        write_adapter(dir, cfg_r2, q_pair("", "BF16", bf16_bytes({0x3F80, 0x4000, 0x4080, 0x4100, 0x4200, 0x4280, 0x4300, 0x4380}),
                                             bf16_bytes({0x3F80, 0x4000, 0x4080, 0x4100, 0x4200, 0x4280, 0x4300, 0x4380, 0x4400, 0x4480, 0x4500, 0x4580})));
        LoraAdapter out; CHECK(load_peft_lora("foo", dir.string(), 1, d, out, err));
        const auto& m = out.layers[0].mats[(size_t) LoraTarget::QProj];
        CHECK(m.rank == 2 && m.in_dim == 4 && m.out_dim == 6 && m.scale == 2.f && m.a_bf16.size() == 8 && m.b_bf16.size() == 12);
        CHECK(m.a_bf16[0] == 0x3F80 && !out.has_mlp && out.max_rank == 2 && out.name == "foo");
        // direct safetensors file path
        LoraAdapter out2; CHECK(load_peft_lora("foo", (dir / "adapter_model.safetensors").string(), 1, d, out2, err));
    }
    // F16: 1.0f = 0x3C00, 2.0f = 0x4000 -> bf16 0x3F80 / 0x4000
    {
        auto dir = base / "f16";
        std::vector<uint8_t> a = f16_bytes({0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800});
        std::vector<uint8_t> b(24, 0); for (int i = 0; i < 12; ++i) { uint16_t v = 0x3C00; std::memcpy(b.data() + i * 2, &v, 2); }
        write_adapter(dir, cfg_r2, q_pair("", "F16", a, b));
        LoraAdapter out; CHECK(load_peft_lora("f16", dir.string(), 1, d, out, err));
        CHECK(out.layers[0].mats[(size_t) LoraTarget::QProj].a_bf16[0] == 0x3F80);
        CHECK(out.layers[0].mats[(size_t) LoraTarget::QProj].a_bf16[1] == 0x4000);
    }
    // F32 1.5 -> bf16 0x3FC0
    {
        auto dir = base / "f32";
        write_adapter(dir, cfg_r2, q_pair("", "F32", f32_bytes({1.5f, 1, 2, 3, 4, 5, 6, 7}), f32_bytes({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})));
        LoraAdapter out; CHECK(load_peft_lora("f32", dir.string(), 1, d, out, err));
        CHECK(out.layers[0].mats[(size_t) LoraTarget::QProj].a_bf16[0] == 0x3FC0);
    }
    // use_rslora + normalized long prefix + has_mlp (mlp gate pair)
    {
        auto dir = base / "rslora";
        auto tensors = q_pair("base_model.model.model.language_model.", "BF16",
                              bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80}),
                              bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80}));
        tensors.push_back({"layers.0.mlp.gate_proj.lora_A.default.weight", "BF16", {2, 4}, bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})});
        tensors.push_back({"layers.0.mlp.gate_proj.lora_B.default.weight", "BF16", {8, 2}, bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})});
        write_adapter(dir, R"({"r":2,"lora_alpha":4,"use_rslora":true})", tensors);
        LoraAdapter out; CHECK(load_peft_lora("rs", dir.string(), 1, d, out, err));
        CHECK(std::fabs(out.layers[0].mats[(size_t) LoraTarget::QProj].scale - 4.f / std::sqrt(2.0f)) < 1e-6f);
        CHECK(out.has_mlp);
    }
    // alpha defaults to r
    {
        auto dir = base / "alpha_default";
        write_adapter(dir, R"({"r":2})", q_pair("", "BF16", bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80}),
                                                  bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})));
        LoraAdapter out; CHECK(load_peft_lora("ad", dir.string(), 1, d, out, err));
        CHECK(out.layers[0].mats[(size_t) LoraTarget::QProj].scale == 1.f);
    }
    // missing B
    {
        auto dir = base / "missing_b";
        write_adapter(dir, cfg_r2, {{"layers.0.self_attn.q_proj.lora_A.default.weight", "BF16", {2, 4}, bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})}});
        LoraAdapter out; CHECK(!load_peft_lora("mb", dir.string(), 1, d, out, err));
    }
    // mismatched rank: B has 3 columns
    {
        auto dir = base / "bad_rank";
        write_adapter(dir, cfg_r2, {{"layers.0.self_attn.q_proj.lora_A.default.weight", "BF16", {2, 4}, bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})},
                                    {"layers.0.self_attn.q_proj.lora_B.default.weight", "BF16", {6, 3}, bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})}});
        LoraAdapter out; CHECK(!load_peft_lora("br", dir.string(), 1, d, out, err));
    }
    // bad shape (3-D)
    {
        auto dir = base / "bad_shape";
        write_adapter(dir, cfg_r2, {{"layers.0.self_attn.q_proj.lora_A.default.weight", "BF16", {2, 2, 2}, bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})}});
        LoraAdapter out; CHECK(!load_peft_lora("bs", dir.string(), 1, d, out, err));
    }
    // bad dtype
    {
        auto dir = base / "bad_dtype";
        write_adapter(dir, cfg_r2, q_pair("", "U8", bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80}),
                                           bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})));
        LoraAdapter out; CHECK(!load_peft_lora("bd", dir.string(), 1, d, out, err));
    }
    // bad name / layer out of range / unknown key
    {
        auto dir = base / "bf16";
        LoraAdapter out; CHECK(!load_peft_lora("bad name", dir.string(), 1, d, out, err));
        CHECK(!load_peft_lora("foo", dir.string(), 0, d, out, err));
        auto dir2 = base / "bad_key";
        write_adapter(dir2, cfg_r2, {{"layers.0.self_attn.unknown_proj.lora_A.default.weight", "BF16", {2, 4}, bf16_bytes({0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80})}});
        CHECK(!load_peft_lora("bk", dir2.string(), 1, d, out, err));
    }
    // truncated safetensors: header_len beyond file
    {
        auto dir = base / "trunc"; fs::create_directories(dir);
        write_text(dir / "adapter_config.json", cfg_r2);
        std::vector<uint8_t> file(8, 0); const uint64_t h = 9999; std::memcpy(file.data(), &h, 8);
        write_file(dir / "adapter_model.safetensors", file);
        LoraAdapter out; CHECK(!load_peft_lora("tr", dir.string(), 1, d, out, err));
    }


    // Negative: duplicate (layer,target,A) via distinct keys, offsets OOB/inverted, non-object header, bad shape/r.
    {
        auto pair = q_pair("", "BF16", bf16_bytes({0x3F80,0x4000,0x4080,0x4100,0x4200,0x4280,0x4300,0x4380}),
                           bf16_bytes({0x3F80,0x4000,0x4080,0x4100,0x4200,0x4280,0x4300,0x4380,0x4400,0x4480,0x4500,0x4580}));
        auto dup = pair; dup.push_back({pair[0].key, "BF16", {2,4}, pair[0].bytes}); // same A slot, raw header keeps both? map dedupes identical key, so use suffix variant below
        auto dup2 = pair; dup2.push_back({"layers.0.self_attn.q_proj.lora_A.other.weight", "BF16", {2,4}, pair[0].bytes});
        LoraAdapter out; auto dir = base / "dup"; write_adapter(dir, cfg_r2, dup2); CHECK(!load_peft_lora("dup", dir.string(), 1, d, out, err));
        (void)dup;
    }
    {
        const std::string hdr_oob = R"({"layers.0.self_attn.q_proj.lora_A.default.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,9999]}})";
        const std::string hdr_inv = R"({"layers.0.self_attn.q_proj.lora_A.default.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[8,0]}})";
        const std::string hdr_shape = R"({"layers.0.self_attn.q_proj.lora_A.default.weight":{"dtype":"BF16","shape":[2.0,4],"data_offsets":[0,16]}})";
        const std::string hdr_big = R"({"layers.0.self_attn.q_proj.lora_A.default.weight":{"dtype":"BF16","shape":[9223372036854775807,9223372036854775807],"data_offsets":[0,16]}})";
        LoraAdapter out;
        write_raw_adapter(base/"oob", cfg_r2, hdr_oob, std::vector<uint8_t>(16,0)); CHECK(!load_peft_lora("oob",(base/"oob").string(),1,d,out,err));
        write_raw_adapter(base/"inv", cfg_r2, hdr_inv, std::vector<uint8_t>(16,0)); CHECK(!load_peft_lora("inv",(base/"inv").string(),1,d,out,err));
        write_raw_adapter(base/"hdrarr", cfg_r2, "[]", std::vector<uint8_t>()); CHECK(!load_peft_lora("ha",(base/"hdrarr").string(),1,d,out,err));
        write_raw_adapter(base/"shapef", cfg_r2, hdr_shape, std::vector<uint8_t>(16,0)); CHECK(!load_peft_lora("sf",(base/"shapef").string(),1,d,out,err));
        write_raw_adapter(base/"shapebig", cfg_r2, hdr_big, std::vector<uint8_t>(16,0)); CHECK(!load_peft_lora("sb",(base/"shapebig").string(),1,d,out,err));
        auto good = q_pair("", "BF16", bf16_bytes({0x3F80,0x4000,0x4080,0x4100,0x4200,0x4280,0x4300,0x4380}),
                           bf16_bytes({0x3F80,0x4000,0x4080,0x4100,0x4200,0x4280,0x4300,0x4380,0x4400,0x4480,0x4500,0x4580}));
        write_adapter(base/"rfloat", R"({"r":2.5,"lora_alpha":4})", good); CHECK(!load_peft_lora("rf",(base/"rfloat").string(),1,d,out,err));
        write_adapter(base/"rbig", R"({"r":16385,"lora_alpha":4})", good); CHECK(!load_peft_lora("rb",(base/"rbig").string(),1,d,out,err));
        write_adapter(base/"rinf", R"({"r":999999999999999999999,"lora_alpha":4})", good); CHECK(!load_peft_lora("ri",(base/"rinf").string(),1,d,out,err));
    }

    if (g_fail == 0) std::printf("model_lora_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
