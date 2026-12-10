#include "native_pipeline.h"
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: tokenize_test <comfy/text_encoders>\n";
        return 2;
    }

    // Recorded from clean ComfyUI 5f0c464, transformers 5.9.0, tokenizers 0.22.2.
    struct Case { const char* text; std::vector<int> anima, t5, moss; };
    const Case cases[] = {
        {"", {151643}, {1}, {248045,846,198,248046,198,248045,74455,198,248068,198}},
        {"A red ceramic teapot on a wooden table, soft morning light, watercolor illustration.",
         {32,2518,42024,1013,89901,389,264,22360,1965,11,8413,6556,3100,11,3015,3423,39034,13},
         {71,1131,8949,2198,3013,30,3,9,5726,953,6,1835,1379,659,6,27610,16779,5,1},
         {248045,846,198,32,2438,40634,979,86809,383,264,21664,1898,11,8153,6353,3000,11,2919,3313,37741,13,248046,198,248045,74455,198,248068,198}},
        {u8"\u3000日本語、お茶。—「急須」！\u00a0",
         {22441,101059,102819,5373,32234,100019,1773,2293,12881,99508,103034,10429,6313,4102},
         {3,2,318,2,55,1},
         {248045,846,198,247359,5205,31171,96971,1710,2218,12512,96891,101152,10119,6115,248046,198,248045,74455,198,248068,198}},
        {u8"Cafe\u0301, crème brûlée… 🍵☕️",
         {34,2577,963,11,1560,24267,1411,29772,133607,1940,11162,235,113,145314,30543},
         {18131,6,20435,29925,721,233,3,2,1},
         {248045,846,198,34,2492,933,11,189628,209239,241308,1873,10838,235,113,17115,243,29545,248046,198,248045,74455,198,248068,198}},
    };
    std::vector<int> qwen, t5;
    for (const auto& test : cases) {
        for (const std::string kind : {"anima", "moss"}) {
            native::tokenize(kind, argv[1], test.text, qwen, t5);
            if (kind == "anima" ? qwen != test.anima || t5 != test.t5 : qwen != test.moss || !t5.empty()) {
                std::cerr << kind << " tokenizer mismatch: " << test.text << '\n';
                return 1;
            }
        }
    }
    std::cout << "8 tokenizer cases matched stock\n";
}
