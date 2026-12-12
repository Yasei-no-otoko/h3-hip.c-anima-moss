#pragma once
#include <string>
#include <vector>

namespace native {
void tokenize(const std::string& kind, const std::string& assets, const std::string& prompt,
              std::vector<int>& qwen_ids, std::vector<int>& t5_ids);
void tokenize_pair(const std::string& kind, const std::string& assets,
                   const std::string& pos_prompt, const std::string& neg_prompt,
                   std::vector<int> (&qwen_ids)[2], std::vector<int> (&t5_ids)[2]);
void encode(const std::string& kind, const std::string& encoder, const std::string& denoiser,
            const std::vector<int> (&qwen_ids)[2], const std::vector<int> (&t5_ids)[2],
            std::vector<float> (&out)[2], int (&tokens)[2], bool auto_dtype = false);
std::vector<float> sample(const std::string& kind, const std::string& path, int side, const std::vector<float>& noise,
                          const std::vector<float> (&ctx)[2], const std::vector<float>& sigmas, float cfg,
                          const std::string& precision);
std::vector<unsigned char> decode(const std::string& kind, const std::string& vae,
                                  const std::vector<float>& latent, int h, int w, bool auto_dtype = false);
int generate(int argc, char** argv);
}
