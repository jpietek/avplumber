#pragma once
// Which composite kernel entry a rect table takes (cuda_rect_scale.cu): the host picks it per frame
// from what the table holds. No CUDA here, so the choice is testable on its own.

namespace avp::mixer {

enum class CompositeEntry {
    Packed4, Yuv, YuvArray, Full, Array, Opacity, OpacityArray, YuvFilter, YuvArrayFilter, YuvWideFilter, Filter,
    RgbFilter, LinearLight, YuvAffine, Affine
};

/// What a table holds: packed RGB(A) layers, faded keys, CUarray sources, filtered or demoted
/// layers, the 4x4 cubic or 8 samples, transformed (sub-pixel or rotated) layers, packed RGB(A)
/// layers under a filter other than bilinear (a table with one has `rgb` and `filter` set too),
/// packed layers averaged in linear light (always filtered ones: `rgb_filter` is set with it).
struct TableKinds {
    bool rgb = false, fade = false, array = false, filter = false, wide = false, affine = false, rgb_filter = false,
         linear_light = false;
};

/// The entry for a table on a canvas of `planes` planes. A table without a transformed layer takes
/// the entry it always took; the affine entries draw every kind, the lean one YUV from linear buffers.
inline CompositeEntry compositeEntry(const TableKinds &k, int planes) {
    if (planes == 1) return CompositeEntry::Packed4;
    if (k.affine) return !k.rgb && !k.array && !k.fade ? CompositeEntry::YuvAffine : CompositeEntry::Affine;
    // RgbFilter and LinearLight are the only entries here that draw packed layers under a filter.
    // They run two blocks per SM where the others run three, so a table whose packed layers are all
    // bilinear (a key over a filtered multiview) keeps Filter, and YUV-only tables the leaner
    // entries. LinearLight is RgbFilter plus the linear-light average, which costs the other layers
    // of its table, so only a table that asks for it pays. A table with a transformed layer does not
    // get it (the check above comes first): an affine entry with that code would be another copy
    // of the module's largest entry, so such a table draws linear_light layers on their codes.
    if (k.filter)
        return k.rgb_filter ? (k.linear_light ? CompositeEntry::LinearLight : CompositeEntry::RgbFilter)
             : k.rgb ? CompositeEntry::Filter
             : k.wide ? CompositeEntry::YuvWideFilter
             : k.array ? CompositeEntry::YuvArrayFilter : CompositeEntry::YuvFilter;
    if (k.fade) return k.array ? CompositeEntry::OpacityArray : CompositeEntry::Opacity;
    if (k.rgb) return k.array ? CompositeEntry::Array : CompositeEntry::Full;
    return k.array ? CompositeEntry::YuvArray : CompositeEntry::Yuv;
}

/// Whether the entry's grid interleaves the planes' rows (cuda_rect_table.h) instead of spanning
/// them in gridDim.z.
inline bool interleavedGrid(CompositeEntry entry) {
    return entry == CompositeEntry::Filter || entry == CompositeEntry::RgbFilter || entry == CompositeEntry::LinearLight;
}

}
