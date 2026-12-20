#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::model {

enum class LoraTarget : size_t {
    QProj = 0, AttnGateProj, KProj, VProj, OProj, MlpGateProj, MlpUpProj, MlpDownProj, Count
};

struct LoraMatrix {
    int rank = 0;
    int64_t in_dim = 0, out_dim = 0;
    float scale = 0.f;
    std::vector<uint16_t> a_bf16;  // [rank, in_dim] row-major
    std::vector<uint16_t> b_bf16;  // [out_dim, rank] row-major
};

struct LoraLayer {
    LoraMatrix mats[(size_t) LoraTarget::Count];
};

struct LoraAdapter {
    std::string name;
    int max_rank = 0;
    bool has_mlp = false;
    std::vector<LoraLayer> layers;
};

bool valid_lora_name(std::string_view name);
bool parse_lora_spec(std::string_view spec, std::string& name, std::string& path, std::string& err);
bool load_peft_lora(const std::string& name, const std::string& path, int n_layers,
                    const std::array<std::pair<int64_t, int64_t>, (size_t) LoraTarget::Count>& expected_dims,
                    LoraAdapter& out, std::string& err);

}  // namespace basalt::model
