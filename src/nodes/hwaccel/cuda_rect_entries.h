#pragma once
// Which composite kernel entry a rect table takes (cuda_rect_scale.cu): the host picks it per frame
// from what the table holds. No CUDA here, so the choice is testable on its own.

namespace avp::mixer {

enum class CompositeEntry {
    Packed4, Yuv, YuvArray, Full, Array, Opacity, OpacityArray, YuvFilter, YuvArrayFilter, YuvWideFilter, Filter,
    YuvAffine, Affine, Yuva, YuvaRgb, Flatten, FlattenLean
};

/// What a table holds: packed RGB(A) layers, faded keys, CUarray sources, filtered or demoted
/// layers, the 4x4 cubic or 8 samples, transformed (sub-pixel or rotated) layers. `yuva`: an alpha
/// layer (AVP_RECT_KIND_YUVA), which only the entries made for such tables draw. `alpha_out`: the
/// canvas is itself an alpha layer (a flattened scene).
struct TableKinds {
    bool rgb = false, fade = false, array = false, filter = false, wide = false, affine = false, yuva = false,
         alpha_out = false;
};

/// The entry for a table on a canvas of `planes` planes. A table without a transformed layer takes
/// the entry it always took; the affine entries draw every kind, the lean one YUV from linear buffers.
inline CompositeEntry compositeEntry(const TableKinds &k, int planes) {
    if (planes == 1) return CompositeEntry::Packed4;
    // An alpha canvas, or an alpha layer under a filter or transformed: the one entry that does
    // everything; an alpha canvas of bilinear, untransformed layers, its lean twin. Alpha layers
    // drawn bilinear have their own two, lean and beside packed layers.
    if (k.alpha_out) return k.affine || k.filter ? CompositeEntry::Flatten : CompositeEntry::FlattenLean;
    if (k.yuva && (k.affine || k.filter)) return CompositeEntry::Flatten;
    if (k.yuva) return k.rgb || k.fade ? CompositeEntry::YuvaRgb : CompositeEntry::Yuva;
    if (k.affine) return !k.rgb && !k.array && !k.fade ? CompositeEntry::YuvAffine : CompositeEntry::Affine;
    // Filter is the only entry that draws packed layers under a filter, and the only one launched on
    // the interleaved grid (cuda_rect_table.h); YUV-only tables keep the leaner entries.
    if (k.filter)
        return k.rgb ? CompositeEntry::Filter : k.wide ? CompositeEntry::YuvWideFilter
             : k.array ? CompositeEntry::YuvArrayFilter : CompositeEntry::YuvFilter;
    if (k.fade) return k.array ? CompositeEntry::OpacityArray : CompositeEntry::Opacity;
    if (k.rgb) return k.array ? CompositeEntry::Array : CompositeEntry::Full;
    return k.array ? CompositeEntry::YuvArray : CompositeEntry::Yuv;
}

}
