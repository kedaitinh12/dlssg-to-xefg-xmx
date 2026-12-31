#pragma once

#include <array>
#include <cstdint>
#include <cmath>
#include <dxgiformat.h>

namespace scene_feed::layers
{
// Only identical, single-sample, full-size display images are comparable.
// The two APIs may expose the same storage through their linear or sRGB view.
inline DXGI_FORMAT Storage(DXGI_FORMAT f) noexcept
{
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R16G16B16A16_FLOAT: return f;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}
template<class Viewport> bool Full(const Viewport& v, uint32_t w, uint32_t h) noexcept
{
    return w && h && std::fabs(v.TopLeftX) < 0.01f && std::fabs(v.TopLeftY) < 0.01f
        && std::fabs(v.Width - float(w)) < 0.01f && std::fabs(v.Height - float(h)) < 0.01f;
}

enum class Draw : uint8_t { Unknown, Opaque, Alpha };
enum class Step : uint8_t { Ignore, Save, Continue, Cancel };
struct Sequence
{
    uintptr_t target = 0;
    uint32_t draws = 0;
    bool scene = false, saved = false;
    bool composed = false;   // XeMFG: the scene is the last pass once more, without the interface it laid over (Aparts)
    // XeMFG: the first that this command list does to the picture is interface, so the scene is from a list before it, as where a game records them on
    // several threads. Which lists come before it is only known when they are handed over (Between). After the capture of nr_asi_hudcap.cpp of
    // DLSSNR-RDNA3 (MIT, Copyright (c) 2026 mochizuki0323), which looks at the order of a picture's lists, too
    bool follows = false;
    void Clear() noexcept { *this = {}; }
    void Scene(uintptr_t id) noexcept { *this = {}; target = id; scene = id != 0; }
    // first: nothing on this list did anything to the picture so far, and it may be looked for across lists
    Step Observe(uintptr_t id, Draw kind, uint32_t vertices, uint32_t instances, bool first = false) noexcept
    {
        if (!id || !vertices || !instances) return Step::Ignore;
        if (first && !target && kind == Draw::Alpha) {
            target = id;
            follows = true;
        }
        if (kind == Draw::Opaque && instances == 1 && (vertices == 3 || vertices == 4 || vertices == 6)) {
            Scene(id);
            return Step::Cancel;
        }
        if (kind != Draw::Alpha || vertices < 6 || vertices % 3 || !(scene || follows) || id != target) {
            Clear();
            return Step::Cancel;
        }
        return ++draws == 1 && !composed ? Step::Save : Step::Continue;
    }
    bool Complete(uintptr_t id) const noexcept { return id && id == target && scene && saved && (draws || composed); }
};

// XeMFG, Vulkan: the picture in one of the window's images before its interface. Copies can only be made between passes, so it is kept before each pass that may be
// the first with interface alone: after one that left the scene in it, or the first of all, where the scene can have been copied in
class BackPicture
{
public:
    void Shown() noexcept { *this = {}; }
    // A pass over it begins. keeps: with what is there. True: copy that
    bool Begins(bool keeps) noexcept
    {
        if (!keeps) { *this = {}; touched_ = before_ = true; return false; }
        before_ = touched_;
        touched_ = true;
        copied_ = !covered_ && (scene_ || !before_);
        return copied_;
    }
    void NotCopied() noexcept { copied_ = false; }
    // It ended, with so many draws of either kind. False: no copy of this picture is what is looked for, so far
    bool Ends(uint32_t scene, uint32_t interface_) noexcept
    {
        const bool copied = copied_;
        copied_ = false;
        if (!scene && !interface_) {        // as it was
            touched_ = before_;
            return covered_;
        }
        if (scene) {
            scene_ = !interface_;
            covered_ = false;
            return false;
        }
        scene_ = false;
        covered_ = covered_ || copied;
        return covered_;
    }

private:
    bool touched_ = false, before_ = false; // by a pass, since it was shown
    bool scene_ = false;                    // the last pass left the scene alone in it
    bool copied_ = false;                   // before the pass that is on
    bool covered_ = false;                  // a copy is there, and only interface came after it
};

// XeMFG: the same over the command lists of one picture, in the order in which they are handed over
struct Between
{
    uintptr_t scene = 0;     // the picture that a list left with the scene alone in it
    uintptr_t covered = 0;   // and the one over which nothing but interface came since
    enum class What : uint8_t { Nothing, Take, Keep };
    void Clear() noexcept { *this = {}; }
    // Take: the picture is as that list kept it before its first interface. Keep: the one that was taken before still is, this one only adds interface
    What List(const Sequence& s) noexcept
    {
        const uintptr_t on = s.target;
        if (s.follows && s.draws && on) {
            if (on == covered) return What::Keep;
            const bool goesOn = on == scene;
            scene = 0;
            covered = goesOn && s.saved ? on : 0;
            return covered ? What::Take : What::Nothing;
        }
        const bool whole = s.Complete(on);
        scene = s.scene && !s.draws && !s.composed ? on : 0;
        covered = whole ? on : 0;
        return whole ? What::Take : What::Nothing;
    }
};

// XeMFG: a game may draw its interface into a texture of its own, and lay it over the scene in the last pass. Such a texture has the picture's size
// and an alpha channel, is cleared every frame, and then only drawn into with alpha: the scene's picture gets opaque draws, a light buffer others.
struct Apart
{
    uintptr_t id = 0;
    uint64_t frame = 0;
    float clear[4]{};
    uint32_t view = 0;       // the DXGI_FORMAT that it was cleared through
    uint32_t draws = 0;
    bool other = false;      // a draw that isn't an interface's
    bool Holds(uint64_t now) const noexcept { return id && frame == now && draws && !other; }
};
class Aparts
{
    std::array<Apart,4> all_{};
    uint32_t next_ = 0;
public:
    void Clear() noexcept { *this = {}; }
    const std::array<Apart,4>& All() const noexcept { return all_; }
    Apart* Find(uintptr_t id, uint64_t now) noexcept
    {
        for (auto& a : all_) if (id && a.id == id && a.frame == now) return &a;
        return nullptr;
    }
    Apart& Cleared(uintptr_t id, uint64_t now, const float* colour, uint32_t view) noexcept
    {
        Apart* at = Find(id,now);
        for (auto& a : all_) if (!at && a.id == id) at = &a;
        if (!at) at = &all_[next_++ % all_.size()];
        *at = {id,now,{colour[0],colour[1],colour[2],colour[3]},view};
        return *at;
    }
    static void Drawn(Apart& a, Draw kind) noexcept
    {
        if (kind == Draw::Alpha) ++a.draws;
        else a.other = true;
    }
};
inline bool HasAlpha(DXGI_FORMAT f) noexcept
{
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R16G16B16A16_UNORM: return true;
    default: return false;
    }
}
// What a texture has to be made as, so that a view of a Storage() format or of its sRGB twin fits
inline DXGI_FORMAT Family(DXGI_FORMAT f) noexcept
{
    return f == DXGI_FORMAT_R8G8B8A8_UNORM ? DXGI_FORMAT_R8G8B8A8_TYPELESS : f == DXGI_FORMAT_B8G8R8A8_UNORM ? DXGI_FORMAT_B8G8R8A8_TYPELESS : f;
}

inline constexpr uint32_t kColumns = 128, kRows = 72, kPoints = kColumns * kRows;
// One 32-bit word per sample. The top bit marks a difference between
// the clean and final RGB. The low byte is the pre-overlay brightness.
class Proof
{
    std::array<uint32_t,kPoints> previous_{};
    uint32_t good_ = 0;
    bool have_ = false;
    uint64_t last_ = 0;
public:
    void Reset() noexcept { good_ = 0; have_ = false; last_ = 0; }
    static constexpr uint32_t kUsual = 3, kAcross = 15; // XeMFG: more where the scene and the interface come from two command lists
    bool Ready(uint64_t frame, uint32_t least = kUsual) const noexcept { return good_ >= least && frame >= last_ && frame - last_ <= 12; }
    bool Count(uint32_t changed, uint32_t common, uint32_t previous, uint32_t moving, uint64_t frame) noexcept
    {
        if (!frame || frame <= last_) return false;
        if (changed > kPoints || previous > kPoints || common > changed || common > previous
            || changed + previous - common > kPoints || moving > kPoints - (changed + previous - common)) {
            Reset();
            return false;
        }
        if (frame - last_ > 12) Reset();
        const bool sparse = changed >= 3 && changed * 4 < kPoints;
        const bool stays = sparse && have_ && common * 3 >= previous + changed;
        if (!sparse || !stays) good_ = 0;
        else if (moving >= kPoints / 40 && good_ <= kAcross) ++good_;
        have_ = sparse;
        last_ = frame;
        return Ready(frame);
    }
    bool Add(const uint32_t* samples, uint64_t frame) noexcept
    {
        if (!samples || !frame || frame <= last_) return false;
        if (frame - last_ > 12) Reset();
        uint32_t changed = 0, common = 0, previous = 0, moving = 0;
        for (uint32_t i = 0; i < kPoints; ++i) {
            const auto p = previous_[i], s = samples[i];
            const bool before = (p >> 31) != 0, now = (s >> 31) != 0;
            previous += before;
            changed += now;
            common += before && now;
            moving += !before && !now && std::abs(int(p & 255u) - int(s & 255u)) >= 8;
            previous_[i] = s;
        }
        return Count(changed,common,previous,moving,frame);
    }
};
}
