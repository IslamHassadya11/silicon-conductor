// Decodes a captured command buffer into one line per packet, for debugging
// what the user-mode driver actually sent.
//
//   tgd_cmddump frame0.cmdbuf

#include <cstdio>
#include <fstream>
#include <vector>

#include "../src/common/packets.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s FILE.cmdbuf\n", argv[0]);
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    std::vector<std::uint32_t> w;
    std::uint32_t x;
    while (f.read(reinterpret_cast<char*>(&x), 4)) w.push_back(x);

    std::size_t i = 0, packets = 0;
    while (i < w.size()) {
        auto op = tgd::headerOp(w[i]);
        auto n = tgd::headerWords(w[i]);
        if (static_cast<std::uint16_t>(op) >= static_cast<std::uint16_t>(tgd::Op::Count) ||
            n != tgd::kPayloadWords[static_cast<int>(op)] || i + 1 + n > w.size()) {
            std::printf("%06zu  <malformed header 0x%08x>\n", i * 4, w[i]);
            return 1;
        }
        std::printf("%06zu  %s\n", i * 4, tgd::describePacket(&w[i]).c_str());
        i += 1 + n;
        ++packets;
    }
    std::printf("-- %zu packets, %zu bytes\n", packets, w.size() * 4);
    return 0;
}
