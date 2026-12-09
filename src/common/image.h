// Writes RGBA8 pixels as a PNG with no external libraries. The image data is
// stored with uncompressed deflate blocks, which every PNG reader accepts.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tgd {

bool writePng(const std::string& path, const std::vector<std::uint32_t>& rgba, std::uint32_t width,
              std::uint32_t height);

}  // namespace tgd
