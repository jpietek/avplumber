#pragma once
// Which composite kernel entry a rect table takes (cuda_rect_scale.cu): the host picks it per frame
// from what the table holds. No CUDA here, so the choice is testable on its own.

namespace avp::mixer {

enum class CompositeEntry {
    Packed4, Yuv, YuvArray, Full, Array, Opacity, OpacityArray, YuvFilter, YuvArrayFilter, YuvWideFilter, Filter,
    RgbFilter, YuvAffine, Affine
};

/// What a table holds: packed RGB(A) layers, faded keys, CUarray sources, filtered or demoted
/// layers, the 4x4 cubic or 8 samples, transformed (sub-pixel or rotated) layers, packed RGB(A)
/// layers under a filter other than bilinear (a table with one has `rgb` and `filter` set too).
struct TableKinds {
    bool rgb = false, fade = false, array = false, filter = false, wide = false, affine = false, rgb_filter = false;
};

/// The entry for a table on a canvas of `planes` planes. A table without a transformed layer takes
/// the entry it always took; the affine entries draw every kind, the lean one YUV from linear buffers.
inline CompositeEntry compositeEntry(const TableKinds &k, int planes) {
    if (planes == 1) return CompositeEntry::Packed4;
    if (k.affine) return !k.rgb && !k.array && !k.fade ? CompositeEntry::YuvAffine : CompositeEntry::Affine;
    // RgbFilter is the only entry here that draws packed layers under a filter. It runs two blocks
    // per SM where the others run three, so a table whose packed layers are all bilinear (a key over
    // a filtered multiview) keeps Filter, and YUV-only tables the leaner entries.
    if (k.filter)
        return k.rgb_filter ? CompositeEntry::RgbFilter : k.rgb ? CompositeEntry::Filter
             : k.wide ? CompositeEntry::YuvWideFilter
             : k.array ? CompositeEntry::YuvArrayFilter : CompositeEntry::YuvFilter;
    if (k.fade) return k.array ? CompositeEntry::OpacityArray : CompositeEntry::Opacity;
    if (k.rgb) return k.array ? CompositeEntry::Array : CompositeEntry::Full;
    return k.array ? CompositeEntry::YuvArray : CompositeEntry::Yuv;
}

/// Whether the entry's grid interleaves the planes' rows (cuda_rect_table.h) instead of spanning
/// them in gridDim.z.
inline bool interleavedGrid(CompositeEntry entry) {
    return entry == CompositeEntry::Filter || entry == CompositeEntry::RgbFilter;
}

}
