#pragma once
#include <ATen/core/Tensor.h>
#include <map>
#include <string>
#include <vector>

namespace native {
class Weights
{
public:
    struct Entry {
        std::vector<int64_t> shape;
        at::ScalarType dtype;
        int64_t start, bytes;
    };
private:
    std::string file_path;
    int64_t file_size = 0;
    mutable at::Tensor mapping;
    std::map<std::string, Entry> entries;
    void ensure_mapped() const;
public:
    explicit Weights(const std::string& path);
    const std::string& path() const { return file_path; }
    bool has(const std::string& name) const { return entries.count(name) != 0; }
    const Entry& info(const std::string& name) const;
    const std::map<std::string, Entry>& all() const { return entries; }
    at::Tensor get(const std::string& name) const;
};
}
