#include "native_weights.h"
#include <ATen/ATen.h>
#include <simdjson.h>
#include <filesystem>
#include <fstream>

namespace native {
Weights::Weights(const std::string& path) : file_path(path)
{
    file_size = static_cast<int64_t>(std::filesystem::file_size(std::filesystem::u8path(path)));
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    uint64_t len = 0;
    TORCH_CHECK(file.read(reinterpret_cast<char*>(&len), 8) && len > 0 && len <= 100000000 && len <= uint64_t(file_size) - 8,
                "Invalid safetensors header: ", path);
    std::string header(len, '\0');
    TORCH_CHECK(file.read(header.data(), len), "Cannot read header: ", path);
    simdjson::dom::parser parser;
    auto root = parser.parse(header).get_object().value();
    const std::map<std::string_view, at::ScalarType> types = {
        {"F32", at::kFloat}, {"F16", at::kHalf}, {"BF16", at::kBFloat16}, {"I8", at::kChar},
        {"U8", at::kByte}, {"I32", at::kInt}, {"I64", at::kLong}, {"BOOL", at::kBool},
    };
    for (auto [key, obj] : root) {
        if (key == "__metadata__") continue;
        auto dtype = obj["dtype"].get_string().value();
        auto type = types.find(dtype);
        TORCH_CHECK(type != types.end(), "Unsupported safetensors dtype: ", dtype, " for ", key);
        auto offsets = obj["data_offsets"].get_array().value();
        TORCH_CHECK(offsets.size() == 2, "Invalid tensor offsets: ", key);
        uint64_t start = offsets.at(0).get_uint64().value(), end = offsets.at(1).get_uint64().value();
        TORCH_CHECK(start <= end && end <= uint64_t(file_size) - len - 8, "Tensor outside file: ", key);
        Entry entry{{}, type->second, int64_t(8 + len + start), int64_t(end - start)};
        int64_t bytes = c10::elementSize(entry.dtype);
        auto shape = obj["shape"].get_array().value();
        for (auto v : shape) {
            int64_t n = v.get_int64().value();
            TORCH_CHECK(n >= 0 && (!n || bytes <= INT64_MAX / n), "Invalid tensor shape: ", key);
            bytes *= n;
            entry.shape.push_back(n);
        }
        TORCH_CHECK(bytes == entry.bytes && entries.emplace(key, entry).second, "Invalid tensor: ", key);
    }
}

void Weights::ensure_mapped() const
{
    if (!mapping.defined())
        mapping = at::from_file(file_path, false, file_size, at::TensorOptions().dtype(at::kByte));
}

const Weights::Entry& Weights::info(const std::string& name) const
{
    auto it = entries.find(name);
    TORCH_CHECK(it != entries.end(), "Missing tensor: ", name);
    return it->second;
}

at::Tensor Weights::get(const std::string& name) const
{
    ensure_mapped();
    const auto& e = info(name);
    auto bytes = mapping.narrow(0, e.start, e.bytes);
    if (e.start % c10::elementSize(e.dtype))
        bytes = bytes.clone();
    return bytes.view(e.dtype).reshape(e.shape);
}

}
