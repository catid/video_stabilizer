#include "test_helpers.hpp"
#include <utility>

int main() {
    using namespace test_util;
    VideoAlignerParams p;
    p.phase_correlate = true;
    SimilarityTransform t;

    // Odd optimal DFT sizes used to shift a stationary frame by half a pixel.
    for (auto [width, height] : {std::pair{45, 27}, std::pair{45, 32}, std::pair{48, 27}}) {
        vstab::Aligner aligner;
        auto one = p;
        one.max_iters = 1;
        one.pyramid_min_width = 100;
        Image frame(width, height, vstab::Format::Gray8);
        fillRandom(frame, 49);
        require(!aligner.align(frame.frame(), t, one));
        for (int i = 0; i < 3; ++i) {
            require(aligner.align(frame.frame(), t, one));
            require(t.maxCornerDisplacement(width, height) < .02);
        }
    }

    // Move through one fixed texture. Both keyframe directions must recover
    // the full pan, also after a disabled pair and with an explicitly rejected seed.
    Image world(672, 480, vstab::Format::BGR24);
    fillRandom(world, 71);
    gaussianBlur(world, 1.4);
    struct Offset {
        int x, y;
    };
    auto frame = [&](Offset offset) { return world.subview(80 - offset.x, 80 - offset.y, 512, 320); };
    vstab::Aligner aligner;
    Offset prev{-32, 8};
    require(!aligner.align(frame(prev), t, p));
    for (Offset pos : {Offset{32, -8}, {-32, 8}, {-28, 5}, {36, -11}, {32, -8}}) {
        p.phase_correlate = pos.x != -28;
        if (prev.x == 36)
            p.phase_correlate_threshold = 2;
        require(aligner.align(frame(pos), t, p));
        t.TX -= pos.x - prev.x;
        t.TY -= pos.y - prev.y;
        require(t.maxCornerDisplacement(512, 320) < .45);
        prev = pos;
    }

    // The phase centroid straddles the DFT wrap at zero. Close to half a
    // period the sign still has to be correct in both tracking directions.
    VideoAlignerParams full;
    full.phase_correlate = true;
    full.pyramid_min_width = 4096;
    full.smallest_fraction = .25f;
    Image tex(320, 180, vstab::Format::Gray8);
    fillRandom(tex, 193774);
    gaussianBlur(tex, 1.1);
    for (Offset d : {Offset{159, 2}, {-3, -89}}) {
        Image moved = shiftWrap(tex, d.x, d.y);
        vstab::Aligner seam;
        require(!seam.align(tex.frame(), t, full));
        for (int sign : {1, -1}) {
            require(seam.align((sign == 1 ? moved : tex).frame(), t, full));
            t.TX -= sign * d.x;
            t.TY -= sign * d.y;
            require(t.maxCornerDisplacement(tex.width, tex.height) < .4);
        }
    }

    // A uniform moving frame can agree at every gradient maximum of
    // this pattern. The following textured pair must still use a fresh seed.
    Image flat(tex.width, tex.height, vstab::Format::Gray8, 113);
    Image pattern(tex.width, tex.height, vstab::Format::Gray8);
    const int wave[] = {0, 1, 0, -1};
    for (int y = 0; y < tex.height; ++y)
        for (int x = 0; x < tex.width; ++x)
            pattern.at(x, y) = uint8_t(113 + 39 * wave[x % 4] + 35 * wave[y % 4]);
    for (bool enabled : {false, true}) {
        for (bool reverse : {false, true}) {
            vstab::Aligner cut;
            full.phase_correlate = enabled;
            full.smallest_fraction = .8f;
            if (reverse)
                require(!cut.align(pattern.frame(), t, full));
            for (const Image* img : {&flat, &pattern, &flat, &tex}) {
                require(!cut.align(img->frame(), t, full));
                require(t.maxCornerDisplacement(tex.width, tex.height) == 0);
            }
            int dx = enabled ? 24 : 2;
            Image moved = shiftWrap(tex, dx, 0);
            require(cut.align(moved.frame(), t, full));
            t.TX -= dx;
            require(t.maxCornerDisplacement(tex.width, tex.height) < .45);
        }
    }
}
