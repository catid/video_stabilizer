// Read packed NV12 on stdin and write packed NV12 with 32 pixels trimmed per edge.
#include "vstab.hpp"
#include <charconv>
#include <cstdio>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static bool write_frame(const vstab::Frame& f) {
    auto plane = [&](const uint8_t* data, size_t pitch, int rows) {
        for (int y = 0; y < rows; ++y)
            if (std::fwrite(data + y * pitch, 1, f.width, stdout) != size_t(f.width))
                return false;
        return true;
    };
    return plane(f.data, f.pitch, f.height) && plane(f.uv, f.uvPitch, f.height / 2);
}

static bool dimension(std::string_view arg, int& value) {
    const auto end = arg.data() + arg.size();
    auto [ptr, ec] = std::from_chars(arg.data(), end, value);
    return ec == std::errc{} && ptr == end && value > 64 && value <= 32766 && value % 2 == 0;
}

int main(int argc, char** argv) {
    int w = 1280, h = 720;
    if (argc != 1 && (argc != 3 || !dimension(argv[1], w) || !dimension(argv[2], h))) {
        std::fputs("Usage: stabilize_pipe [width height] (even, 66..32766)\n", stderr);
        return 2;
    }
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1)
        return 1;
#endif
    const size_t pitch = w;
    std::vector<uint8_t> bytes(pitch * h * 3 / 2);
    vstab::Frame frame{bytes.data(), w, h, pitch, vstab::Format::NV12, bytes.data() + pitch * h, pitch};
    vstab::Stream stream;
    vstab::Output out;
    for (;;) {
        size_t n = std::fread(bytes.data(), 1, bytes.size(), stdin);
        if (n == 0 && std::feof(stdin) && !std::ferror(stdin))
            break;
        if (n != bytes.size()) {
            std::fputs("Incomplete NV12 frame or input error\n", stderr);
            return 1;
        }
        // The stream copies the input. Consume its borrowed output before the next call.
        if (stream.push(frame, out) && !write_frame(out.image))
            return 1;
    }
    while (stream.flush(out))
        if (!write_frame(out.image))
            return 1;
    return std::fflush(stdout) == 0 ? 0 : 1;
}
