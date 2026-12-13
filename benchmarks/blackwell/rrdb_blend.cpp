// CPU composition for 832 x 1216 -> 3328 x 4864. Preserve Comfy's row-major tile order.
// The overlap is 128 output pixels. All weights are exact multiples of 1/16384.
namespace {
constexpr int width = 3328, height = 4864, plane = width * height;
constexpr int border = 128, stride = 1920;
constexpr float total = 129.f / 128.f;

inline float ramp(int i, int length) {
    if (i < border) return (i + 1) / 128.f;
    if (i >= length - border) return (length - i) / 128.f;
    return 1.f;
}

template<bool previous, bool finish, bool middle>
void span(const float* __restrict src, float* __restrict dst, int x0, int w,
          int first, int last, float wy, float dy) {
    for (int x = first; x < last; ++x) {
        const float wx = middle ? 1.f : ramp(x, w);
        const float mask = wx * wy;
        const float divisor = (x0 && x < border ? total : wx) * dy;
        for (int c = 0; c < 3; ++c) {
            const float weighted = src[3*x + c] * mask;
            float& out = dst[c*plane + x];
            const float sum = previous ? out + weighted : weighted;
            out = finish ? sum / divisor : sum;
        }
    }
}

template<bool top, bool bottom>
void row(const float* src, float* dst, int x0, int w, float wy) {
    const float dy = top ? total : wy;
    if (x0)
        span<true, !bottom, false>(src, dst, x0, w, 0, border, wy, dy);
    else
        span<top, !bottom, false>(src, dst, x0, w, 0, border, wy, dy);

    // Interior pixels have exactly one contribution with unit weight.
    if (!top && !bottom && wy == 1.f) {
        for (int x = border; x < w - border; ++x) {
            dst[x] = src[3*x];
            dst[plane + x] = src[3*x + 1];
            dst[2*plane + x] = src[3*x + 2];
        }
    } else {
        span<top, !bottom, true>(src, dst, x0, w, border, w-border, wy, dy);
    }
    if (x0 + w == width)
        span<top, !bottom, false>(src, dst, x0, w, w-border, w, wy, dy);
    else
        span<top, false, false>(src, dst, x0, w, w-border, w, wy, dy);
}
}

extern "C" __declspec(dllexport) int blend_tile(float* out, const float* tile, int i, int h, int w) {
    if (!out || !tile || i < 0 || i >= 6 || h != (i < 4 ? 2048 : 1024)
        || w != (i % 2 ? 1408 : 2048)) return 0;
    const int y0 = i / 2 * stride, x0 = i % 2 * stride;
    for (int y = 0; y < h; ++y) {
        const float* src = tile + y * 3 * w;
        float* dst = out + (y0 + y) * width + x0;
        const float wy = ramp(y, h);
        if (y0 && y < border)
            row<true, false>(src, dst, x0, w, wy);
        else if (y0 + h < height && y >= h - border)
            row<false, true>(src, dst, x0, w, wy);
        else
            row<false, false>(src, dst, x0, w, wy);
    }
    return 1;
}
