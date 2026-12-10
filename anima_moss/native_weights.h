#pragma once
#include <ATen/core/Tensor.h>
#include <map>
#include <string>
#include <vector>

namespace native {
class Weights
{
    struct Entry {
        std::vector<int64_t> shape;
        at::ScalarType dtype;
        int64_t start, bytes;
    };
    at::Tensor mapping;
    std::map<std::string, Entry> entries;
public:
    explicit Weights(const std::string& path);
    bool has(const std::string& name) const { return entries.count(name) != 0; }
    at::Tensor get(const std::string& name) const;
};
}
