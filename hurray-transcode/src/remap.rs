//! The dense remap engine: one element mover for every pair of dense layouts.
//!
//! A conversion is one loop over the output index space, reading at the source's
//! addressing and writing at the target's. What differs between layouts is only how an
//! index becomes an offset, and that is [`Addressing`]'s three forms — a stride vector for
//! the affine family, a per-axis offset table for tiled and Morton, Skilling's transform
//! for Hilbert. There is no per-layout code in the loop, and none should be added: a new
//! dense layout is a new way to fill an `Addressing`, which
//! `hurray_core::layout::LayoutDescriptor::separable_axis_offsets` already answers for
//! every separable one.
//!
//! # One engine, two address units
//!
//! Every address here is in the plan's own unit, which [`ElementWidth`] decides: **bytes**
//! for a whole-byte element type, **bits** for a packed one, whose elements are bit fields
//! several to a byte. The arithmetic is identical — a layout's element strides and offset
//! tables are scaled by the element's width in that unit — so there is one addressing
//! engine and one overflow proof, not two. What the unit changes is the leaf: a byte copy,
//! or a bit-field move through `hurray_core::PackedField`. Converting a unit back to bytes
//! goes through [`Geometry::byte_offset`] and [`Geometry::byte_extent`], the only two
//! places that may.
//!
//! # The arithmetic contract
//!
//! Every address this module computes is **proved representable at planning time**, so the
//! run loop can use plain `int64` arithmetic without a per-element check. [`Geometry`] is
//! where that proof is established: it computes the per-axis byte contributions and the
//! lowest and highest byte a layout addresses in checked `int128`, and refuses the
//! conversion unless all of them fit in `int64` *and* inside the largest slice this host
//! can address. The
//! argument the loop then relies on is recorded on [`address_of`].
//!
//! # Maintenance: the proof is a standing obligation, not a one-time check
//!
//! The arithmetic above is sound only while every address the engine computes comes from
//! the same validated [`Geometry`]. An optimization that adds a faster path — a wider bulk
//! copy, a per-axis specialisation, a precomputed row table — inherits that obligation, and
//! the cost of breaking it is an out-of-bounds write through the raw pointer in
//! `parallel.rs`. Three rules keep it:
//!
//! 1. **Every address comes from [`address_of`].** No open-coded
//!    `base + index × stride`: the bound in its doc comment is stated for that function's
//!    arithmetic, and a copy of the arithmetic elsewhere is not covered by it.
//! 2. **Every bulk copy stays inside one run of the cover.** A copy of `n` elements is in
//!    bounds because those `n` elements are consecutive cover indices along the last axis
//!    *and* both layouts advance that axis by exactly one element across the whole run —
//!    which is what [`Remap::run_len`] establishes, by a stride comparison for an affine
//!    layout, by walking the axis table for a tiled or Morton one (a tiled axis is
//!    contiguous inside a tile and jumps at its boundary), and by walking **both** tables
//!    together when each side has one. A path that copies across an
//!    axis boundary, or at a stride other than 1, needs its own bound before it can be
//!    trusted.
//! 3. **Every path is named in a test.** `path_selection_is_explicit` pins which layout
//!    pairs choose which path, so deleting or bypassing one is a test failure rather than a
//!    silent loss of coverage, and `address_safety.rs` runs each path against an independent
//!    oracle on both destination implementations.
//!
//! There are three paths today — one element at a time, one copy per contiguous run, and
//! one bit field at a time for a packed type — three addressing forms, and two
//! destinations, the safe slice and the shared raw pointer. A fourth of any of them is
//! where to re-read this list.
//!
//! The packed path adds one obligation the others do not have: it **reads** the
//! destination, because writing a bit field means read-modify-writing the byte it shares.
//! That is sound only while a packed destination is a single work item, which
//! [`Remap::new`] establishes and `parallel.rs`'s step 3 depends on.

use std::ops::Range;

use hurray_core::layout::addressing::HilbertCoder;
use hurray_core::{strides_provably_distinct, Distinctness, Shape, SubByteWidth};

use crate::cast::{Cast, Gate, Refused};
use crate::dequant::Dequant;
use crate::dest::DestinationBytes;
use crate::packed;
use crate::quant::{Encoding, Quant, ValueRange, Values};
use crate::width::ElementWidth;
use crate::{Error, Result, RunReport};

/// Bytes of output a single work item aims to cover.
///
/// Large enough that the per-item setup (an index decode and a stride dot product) is
/// noise against the copying, small enough that a few-megabyte tensor still has items
/// left to steal on a many-core fan-out. Not a knob: a work item is an implementation
/// detail of the partition, and a caller that wants different granularity wants
/// `run_range` (ADR-044 § 6).
const TARGET_ITEM_BYTES: u64 = 256 * 1024;

/// The largest address, in the plan's own unit, a run can be asked to reach.
///
/// Rust caps a slice at `isize::MAX` bytes, so a destination beyond this cannot be handed
/// over at all, whatever the caller allocates it from — which makes it a planning-time
/// refusal rather than a run-time surprise. It is also what keeps every address in
/// [`Geometry`] convertible to `usize` without a narrowing check in the loop.
///
/// A packed plan addresses **bits**, so the same number bounds its span eight times
/// sooner than the host's byte limit would. That is deliberately conservative rather than
/// scaled: the bound is what keeps a bit address inside `int64` and inside `usize` on a
/// 32-bit host alike, and a tensor of `2^60` packed bytes is refused by name
/// ([`Error::BeyondHostLimit`]) rather than silently narrowed.
const ADDRESSABLE_LIMIT: i128 = isize::MAX as i128;

/// How a layout turns a logical index into an offset from its base, in the plan's address
/// unit (bytes, or bits for a packed element type).
///
/// Three forms cover every dense layout the format defines, and the split is by what the
/// address *needs*, not by layout tag:
///
/// | Form | Address | Layouts |
/// |---|---|---|
/// | [`Addressing::Affine`] | `Σ idx[k] × unit_stride[k]` | row-major, column-major, strided |
/// | [`Addressing::Separable`] | `Σ unit_table[k][idx[k]]` | tiled, Morton |
/// | [`Addressing::Hilbert`] | one transform over the whole index | Hilbert |
///
/// `Affine` is a special case of `Separable` and is kept apart anyway: a stride costs no
/// memory per index, and an axis can be millions of elements long.
#[derive(Debug, Clone)]
pub(crate) enum Addressing {
    /// Per-axis strides in address units: `stride[k] × scale`.
    Affine { unit_strides: Vec<i64> },
    /// Per-axis contributions in address units, one entry per logical index on that axis, from
    /// `hurray_core::layout::LayoutDescriptor::separable_axis_offsets`.
    Separable { unit_tables: Vec<Vec<i64>> },
    /// Skilling's transform, which mixes the coordinates and so has no per-axis form.
    Hilbert { coder: HilbertCoder, scale: i64 },
}

impl Addressing {
    /// The affine form, from a layout's element strides.
    pub(crate) fn affine(strides: &[i64], scale: u64) -> Result<Self> {
        let eb = i128::from(scale);
        let unit_strides = strides
            .iter()
            .map(|&stride| {
                fits_i64(
                    i128::from(stride)
                        .checked_mul(eb)
                        .ok_or(hurray_core::Error::AddressOverflow)?,
                )
            })
            .collect::<Result<Vec<i64>>>()?;
        Ok(Self::Affine { unit_strides })
    }

    /// The separable form, from a layout's per-axis element-offset tables.
    pub(crate) fn separable(tables: Vec<Vec<i64>>, scale: u64) -> Result<Self> {
        let eb = i128::from(scale);
        let unit_tables = tables
            .into_iter()
            .map(|table| {
                table
                    .into_iter()
                    .map(|offset| {
                        fits_i64(
                            i128::from(offset)
                                .checked_mul(eb)
                                .ok_or(hurray_core::Error::AddressOverflow)?,
                        )
                    })
                    .collect::<Result<Vec<i64>>>()
            })
            .collect::<Result<Vec<Vec<i64>>>>()?;
        Ok(Self::Separable { unit_tables })
    }

    /// The Hilbert form, which computes an offset from the whole index at once.
    pub(crate) fn hilbert(coder: HilbertCoder, scale: u64) -> Result<Self> {
        Ok(Self::Hilbert {
            coder,
            scale: fits_i64(i128::from(scale))?,
        })
    }

    /// The offset of `idx` from the layout's base, in address units.
    ///
    /// Overflow is impossible for an index of the shape this addressing was built for:
    /// see [`address_of`], which states the proof and is the only caller.
    #[inline]
    fn offset(&self, idx: &[u64]) -> i64 {
        match self {
            Self::Affine { unit_strides } => idx
                .iter()
                .zip(unit_strides.iter())
                .fold(0i64, |acc, (&i, &unit_stride)| acc + i as i64 * unit_stride),
            Self::Separable { unit_tables } => {
                idx.iter()
                    .zip(unit_tables.iter())
                    .fold(0i64, |acc, (&i, table)| {
                        debug_assert!(
                            (i as usize) < table.len(),
                            "index {i} outside the axis table built for this shape"
                        );
                        acc + table[i as usize]
                    })
            }
            // The cast is lossless because `extremes` reported this layout's highest
            // address and `geometry` refused the conversion unless it fit `isize::MAX`.
            Self::Hilbert { coder, scale } => coder.element_offset(idx) as i64 * scale,
        }
    }

    /// The extreme low and high offsets this addressing reaches over `dims`, each clamped
    /// past zero, in checked `int128`.
    ///
    /// Clamping is what makes the pair bound every **partial** sum and not just the total:
    /// `low` only ever accumulates terms at most 0 and `high` terms at least 0, so
    /// dropping any subset of axes from a sum keeps it inside `[low, high]`. That is the
    /// property [`address_of`]'s proof rests on.
    fn extremes(&self, dims: &[u64], scale: u64) -> Result<(i128, i128)> {
        let mut low: i128 = 0;
        let mut high: i128 = 0;
        let mut add = |term: i128| -> Result<()> {
            let slot = if term < 0 { &mut low } else { &mut high };
            *slot = slot
                .checked_add(term)
                .ok_or(hurray_core::Error::AddressOverflow)?;
            Ok(())
        };
        match self {
            Self::Affine { unit_strides } => {
                for (&unit_stride, &dim) in unit_strides.iter().zip(dims.iter()) {
                    // The extreme index on an axis is the only one that can be extreme in
                    // the offset, because the contribution is linear in the index.
                    let extent = i128::from(dim - 1);
                    add(i128::from(unit_stride)
                        .checked_mul(extent)
                        .ok_or(hurray_core::Error::AddressOverflow)?)?;
                }
            }
            Self::Separable { unit_tables } => {
                for table in unit_tables {
                    // A table's contribution is not monotone in the index — a tiled axis
                    // steps back to the tile's start at every boundary — so both ends come
                    // from a scan rather than from the last index.
                    add(i128::from(table.iter().copied().min().unwrap_or(0)))?;
                    add(i128::from(table.iter().copied().max().unwrap_or(0)))?;
                }
            }
            Self::Hilbert { coder, scale: _ } => {
                // The curve is a bijection onto its padded cube and every dimension fills
                // it (`hilbert.md § Validity Constraints`), so the offsets are exactly
                // `0 ..= 2^(rank × order) - 1` and no scan is needed.
                let cells = i128::from(coder.buffer_elements()?);
                add((cells - 1)
                    .checked_mul(i128::from(scale))
                    .ok_or(hurray_core::Error::AddressOverflow)?)?;
            }
        }
        Ok((low, high))
    }

    /// Whether answering [`Addressing::unit_run`] costs a walk of the axis rather than a
    /// comparison.
    ///
    /// Not a detail: `run_len` asks the cheap side first and passes its answer down as the
    /// other's limit, so a scan never runs past a bound the other side has already set —
    /// and never runs at all when that bound is one element. Without the ordering, a tiled
    /// source feeding a Hilbert destination rescans the whole remaining tile row for every
    /// single element the destination then refuses to batch, which is quadratic in the row.
    fn scans(&self) -> bool {
        matches!(self, Self::Separable { .. })
    }

    /// How many consecutive indices from `start` on `axis` advance by exactly one element,
    /// capped at `limit`.
    ///
    /// One means "no run": the caller moves a single element. A value above one licenses a
    /// single bulk copy of that many elements, which is only sound because both layouts
    /// step one element at a time across the whole run — the second maintenance rule on
    /// this module.
    fn unit_run(&self, axis: usize, start: u64, limit: u64, scale: i64) -> u64 {
        match self {
            Self::Affine { unit_strides } => {
                if unit_strides.get(axis) == Some(&scale) {
                    limit
                } else {
                    1
                }
            }
            Self::Separable { unit_tables } => {
                let table = &unit_tables[axis];
                let start = start as usize;
                let mut n = 1u64;
                // A tiled axis is contiguous *within* a tile and jumps at its boundary, so
                // the run is found by walking rather than by a stride comparison.
                while n < limit
                    && table[start + n as usize] - table[start + n as usize - 1] == scale
                {
                    n += 1;
                }
                n
            }
            // Consecutive Hilbert indices move one step in index space, which is the
            // opposite of what a run needs: one step in *storage* for one step along the
            // last axis. Only an accidental pair would qualify, and recognising it costs
            // more than it saves.
            Self::Hilbert { .. } => 1,
        }
    }

    /// Whether two addressings place every index of `dims` at the same offset.
    ///
    /// Sufficient, not necessary: two separable forms could differ by constants that
    /// cancel across axes and still agree everywhere. A missed equality costs a copy that
    /// reproduces the source exactly, never a wrong answer, and the case that matters —
    /// a target spelling the source's own layout — is caught.
    pub(crate) fn addresses_identically(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Affine { unit_strides: a }, Self::Affine { unit_strides: b }) => a == b,
            (Self::Separable { unit_tables: a }, Self::Separable { unit_tables: b }) => a == b,
            (
                Self::Hilbert {
                    coder: a,
                    scale: ae,
                },
                Self::Hilbert {
                    coder: b,
                    scale: be,
                },
            ) => a == b && ae == be,
            _ => false,
        }
    }
}

/// The validated address geometry of one tensor: where its elements live, relative to the
/// start of its buffer.
///
/// Every field is in the plan's **address unit** — bytes for a whole-byte element type,
/// bits for a packed one ([`ElementWidth`]). The unit is carried here rather than left to
/// the caller because two of the plan's published numbers are in bytes whatever the unit,
/// and [`Geometry::byte_offset`] and [`Geometry::byte_extent`] are the only way to reach
/// them.
///
/// Constructing one is the proof obligation; using one is arithmetic that cannot fail.
#[derive(Debug, Clone)]
pub(crate) struct Geometry {
    /// Address of logical element `[0, …, 0]`, from the start of the buffer. Equal to the
    /// descriptor's `byte_offset` for a source (scaled into the unit), and chosen by the
    /// plan for a destination — non-zero exactly when a stride is negative, or when a
    /// packed base had to be rounded up to a byte boundary.
    base: i64,
    /// How this layout turns an index into an offset from `base`.
    addressing: Addressing,
    /// One past the highest address **any index addresses**. The bound the run loop's
    /// arithmetic is proved against; never above `extent`.
    addressed_end: u64,
    /// One past the last address of the smallest buffer that can hold this tensor — the
    /// layout's own buffer size. Above `addressed_end` for a padded layout, whose
    /// boundary tiles or unused curve cells are storage no index reaches
    /// (`tiled.md § Boundary Padding`, `morton.md § Buffer Size`). Zero for an empty
    /// tensor, which addresses nothing.
    extent: u64,
    /// The lowest address the layout reaches, from the start of the buffer. Never
    /// negative: that is checked at construction.
    lowest: u64,
    /// The unit every field above is in, and one element's width in it.
    width: ElementWidth,
}

impl Geometry {
    /// The byte address of logical element `[0, …, 0]`, which is a descriptor's
    /// `byte_offset`.
    pub(crate) fn byte_offset(&self) -> u64 {
        // Non-negative by construction (checked in `geometry`).
        self.width.byte_offset(self.base as u64)
    }

    /// One past the last byte of the smallest buffer that can hold this tensor, padding
    /// included.
    ///
    /// The base and the span are converted separately because a packed type's buffer rule
    /// rounds the *span* up to whole packing groups, and those groups are relative to the
    /// tensor's `byte_offset` rather than to the buffer's start.
    pub(crate) fn byte_extent(&self) -> u64 {
        // An empty tensor addresses nothing, so it has no span to convert and the
        // subtraction below would not be meaningful for it — its `extent` is 0 while its
        // base need not be. What it still has is a base, and `metadata.md § byte_offset`
        // requires a `byte_offset` to be within its buffer whether or not any element
        // follows it, so the buffer reaches the base and stops there. Every non-empty
        // tensor has `extent ≥ base + one element`.
        if self.extent == 0 {
            return self.width.byte_offset(self.base as u64);
        }
        let base = self.base as u64;
        self.width.byte_offset(base) + self.width.byte_span(self.extent - base)
    }

    /// The physical storage extent in address units — bits for a packed tensor. One past
    /// the last bit **a stored element occupies**, which is where its buffer's unused tail
    /// bits begin.
    pub(crate) fn extent(&self) -> u64 {
        self.extent
    }

    /// One past the last bit of the buffer this tensor's layout needs: the tail bits an
    /// incomplete final packing group leaves unused run from [`Geometry::extent`] to here.
    pub(crate) fn padded_end(&self) -> u64 {
        self.byte_extent() * 8
    }

    /// The addressing this geometry walks.
    pub(crate) fn addressing(&self) -> &Addressing {
        &self.addressing
    }

    /// One element's width, and with it the unit every address in this geometry is in.
    pub(crate) fn width(&self) -> ElementWidth {
        self.width
    }

    /// How many consecutive indices from `start` on `axis` this layout stores
    /// contiguously, capped at `limit`.
    ///
    /// One side only, unlike [`Remap::run_len`], which measures the run **both** sides
    /// agree on. That is the right question for a fill, whose source is a constant: there
    /// is no second side to outrun.
    pub(crate) fn contiguous_run(&self, axis: usize, start: u64, limit: u64) -> u64 {
        self.addressing
            .unit_run(axis, start, limit, self.width.scale() as i64)
    }
}

/// The geometry of a tensor whose base address is already fixed — a source, whose
/// `byte_offset` its descriptor declares.
pub(crate) fn source_geometry(
    dims: &[u64],
    addressing: Addressing,
    byte_offset: u64,
    width: ElementWidth,
    buffer_elements: Option<u64>,
) -> Result<Geometry> {
    // A declared `byte_offset` is in bytes; the base is in the plan's unit. For a packed
    // tensor that is bits, and the product is exact — `memory-layout.md § byte_offset`
    // requires a sub-byte tensor to start at a byte boundary, so element [0, …, 0] is at
    // bit phase 0 and no source can ask for a base part-way through a byte.
    let base = i128::from(byte_offset)
        .checked_mul(i128::from(width.units_per_byte()))
        .ok_or(hurray_core::Error::AddressOverflow)?;
    geometry(dims, addressing, base, width, buffer_elements)
}

/// The geometry of a tensor this plan is placing — a destination, whose base the plan
/// chooses unless the caller asked for one.
///
/// `byte_offset` is the placement the target requested, if any. Without one the base is
/// the layout's own negative reach: a negative stride reverses an axis, so element
/// `[0, …, 0]` is not the lowest address the tensor touches, and the plan must put it that
/// far into the buffer. For non-negative strides the base is then 0.
///
/// A requested offset is used as given, and it is not separately validated against that
/// reach: an offset too low for the layout leaves the lowest address below the buffer, and
/// [`geometry`] already refuses exactly that with [`Error::LayoutReachesBelowBuffer`]. An
/// offset above the minimum is slack below the tensor, which belongs to no element.
pub(crate) fn destination_geometry(
    dims: &[u64],
    addressing: Addressing,
    width: ElementWidth,
    buffer_elements: Option<u64>,
    byte_offset: Option<u64>,
) -> Result<Geometry> {
    if let Some(byte_offset) = byte_offset {
        // A requested placement is a declared one: the two differ in who chose it, not in
        // how it is read, so the scaling and its refusals are the source's.
        return source_geometry(dims, addressing, byte_offset, width, buffer_elements);
    }
    // Measured from a base of 0 first, purely to learn how far below it the layout reaches.
    let reach = if dims.contains(&0) {
        0
    } else {
        addressing.extremes(dims, width.scale())?.0
    };
    // The base is that reach, rounded **up** to a byte boundary for a packed destination:
    // the output descriptor's `byte_offset` is a byte count, and
    // `memory-layout.md § byte_offset` requires a sub-byte tensor's to point at a byte
    // boundary, so a base of (say) 12 bits is not expressible as a descriptor at all.
    // Rounding up leaves at most 7 bits of slack below the lowest element, which belong to
    // no element and are left exactly as the caller allocated them — leading slack is not
    // trailing padding: `memory-layout.md § Sub-Byte Types § Padding bits` makes bits
    // belonging to no addressed element unspecified, and excepts only the final group's
    // tail, which is cleared.
    // `-reach` is non-negative, so rounding up is plain arithmetic: `i128::div_ceil` is
    // still unstable.
    let units_per_byte = i128::from(width.units_per_byte());
    let base = (-reach + units_per_byte - 1) / units_per_byte * units_per_byte;
    geometry(dims, addressing, base, width, buffer_elements)
}

/// Computes and validates a tensor's byte geometry.
///
/// All arithmetic is checked `int128`, and every value the run loop will use is narrowed
/// only after it has been shown to fit. The three refusals this produces are the whole
/// arithmetic surface: an overflow beyond `int128`, a value beyond `int64`, and an extent
/// beyond what this host can address.
///
/// `buffer_elements` is the layout's own buffer size in elements, which the caller takes
/// from `hurray_core::layout::LayoutDescriptor::buffer_element_count`. It is not derived
/// from the addressing: a padded layout stores more than its indices reach, and that
/// difference is exactly what a destination allocation must include. `None` means the
/// layout stores exactly what it addresses, which is the affine family — passing its span
/// through `buffer_element_count` instead would lose a distinction, since that function's
/// `int64` arithmetic reports an overflow where the honest answer is "representable, but
/// wider than this host can address".
fn geometry(
    dims: &[u64],
    addressing: Addressing,
    base: i128,
    width: ElementWidth,
    buffer_elements: Option<u64>,
) -> Result<Geometry> {
    let scale = width.scale();
    let eb = i128::from(scale);

    // An empty tensor addresses nothing, so it has no span and needs no buffer. The
    // spec's (dim - 1) arithmetic has no meaning for it.
    if dims.contains(&0) {
        let base = fits_i64(base)?;
        if base < 0 {
            return Err(hurray_core::Error::AddressOverflow.into());
        }
        return Ok(Geometry {
            base,
            addressing,
            addressed_end: 0,
            extent: 0,
            lowest: base as u64,
            width,
        });
    }

    // Every index along an axis is cast to `int64` in the address loop, so the largest of
    // them has to fit. Checking it outright is what lets `address_of` state its proof
    // without a case analysis.
    for &dim in dims {
        if i64::try_from(dim - 1).is_err() {
            return Err(Error::BeyondHostLimit {
                what: "a dimension of the shape",
                value: i128::from(dim),
                limit: i128::from(i64::MAX),
            });
        }
    }

    let (low_sum, high_sum) = addressing.extremes(dims, scale)?;
    let lowest = base
        .checked_add(low_sum)
        .ok_or(hurray_core::Error::AddressOverflow)?;
    let addressed_end = base
        .checked_add(high_sum)
        .and_then(|high| high.checked_add(eb))
        .ok_or(hurray_core::Error::AddressOverflow)?;
    if lowest < 0 {
        // For a source this is an invalid descriptor: `strided.md § Element Address`
        // requires `byte_offset` to put element [0, …, 0] far enough into the buffer that
        // every element is addressable. For a destination it is a placement the target
        // asked for and the layout cannot be put at; a base the plan derives itself never
        // reaches below the buffer.
        //
        // Both numbers are reported in bytes whatever the plan's address unit: a packed
        // layout addresses bits, and a bit count labelled `byte_offset` would be read as
        // a different placement entirely. The reach is floored, so one bit below the
        // buffer is reported as one byte below it.
        return Err(Error::LayoutReachesBelowBuffer {
            byte_offset: width.byte_offset(u64::try_from(base).unwrap_or(u64::MAX)),
            below: lowest.div_euclid(i128::from(width.units_per_byte())),
        });
    }
    // The buffer runs from the lowest address reached to that point plus the layout's own
    // element count — which is where a padded layout's storage exceeds its reach.
    let extent = match buffer_elements {
        Some(elements) => {
            let extent = lowest
                .checked_add(
                    i128::from(elements)
                        .checked_mul(eb)
                        .ok_or(hurray_core::Error::AddressOverflow)?,
                )
                .ok_or(hurray_core::Error::AddressOverflow)?;
            debug_assert!(
                extent >= addressed_end,
                "a layout's buffer size ({extent}) must cover what it addresses \
                 ({addressed_end})"
            );
            extent.max(addressed_end)
        }
        None => addressed_end,
    };
    if extent > ADDRESSABLE_LIMIT {
        return Err(Error::BeyondHostLimit {
            what: if width.packed().is_some() {
                "the bit extent of a packed tensor's layout"
            } else {
                "the byte extent of a tensor's layout"
            },
            value: extent,
            limit: ADDRESSABLE_LIMIT,
        });
    }
    // Every endpoint is now in [0, isize::MAX], so they fit int64 and usize alike.
    Ok(Geometry {
        base: fits_i64(base)?,
        addressing,
        addressed_end: addressed_end as u64,
        extent: extent as u64,
        lowest: lowest as u64,
        width,
    })
}

/// The run **two** separable sides agree on, walked together.
///
/// Asking each side in turn bounds the work by the *first* side's run, which can be
/// arbitrarily longer than the answer they settle on. A tiled destination whose last axis
/// is one long tile scans the whole row, and a tiled source of tile width 2 then caps the
/// copy at two elements — so the scan costs `O(row)` for `O(1)` of copying, which is
/// quadratic over the row. Walking the two tables together stops at the **shorter** run, so
/// a scan costs what the copy it licenses is worth. No planning memory, and no change to
/// the answer.
///
/// Only the separable pair needs this: every other form answers in constant time, so for
/// those, asking in turn (cheap side first) is already optimal.
#[inline]
fn joint_unit_run(a: &[i64], b: &[i64], start: u64, limit: u64, scale: i64) -> u64 {
    let start = start as usize;
    let mut n = 1u64;
    while n < limit {
        let i = start + n as usize;
        if a[i] - a[i - 1] != scale || b[i] - b[i - 1] != scale {
            break;
        }
        n += 1;
    }
    n
}

/// Which run policy a pair of geometries admits (see [`Runs`]).
fn run_policy(src: &Geometry, dst: &Geometry, rank: usize, width: ElementWidth) -> Runs {
    // A rank-0 tensor is a single element: there is no row to copy.
    if rank == 0 {
        return Runs::Single;
    }
    // A packed element moves one at a time. A run of them *is* contiguous in both layouts
    // when both strides are one, but copying it as bytes needs more than contiguity: the
    // two sides must share a bit phase, and the run's ends must be reconciled with the
    // partial bytes they land in. Those are separate proof obligations and a separately
    // reviewable optimization — the int4 benchmark in `benches/` is what should justify it
    // (#298).
    if width.packed().is_some() {
        return Runs::Single;
    }
    let last = rank - 1;
    let eb = width.scale() as i64;
    // A side that can never advance the last axis one element at a time settles it for
    // both: a copy spans two elements only if *both* layouts step through them.
    let batches = |addressing: &Addressing| match addressing {
        Addressing::Affine { unit_strides } => unit_strides.get(last) == Some(&eb),
        Addressing::Separable { unit_tables } => unit_tables
            .get(last)
            .map(|table| table.windows(2).any(|pair| pair[1] - pair[0] == eb))
            .unwrap_or(false),
        Addressing::Hilbert { .. } => false,
    };
    if !batches(src.addressing()) || !batches(dst.addressing()) {
        return Runs::Single;
    }
    // Both affine with a unit stride: the run is the rest of the axis, every time.
    if !src.addressing().scans() && !dst.addressing().scans() {
        return Runs::WholeLastAxis;
    }
    Runs::Measured
}

fn fits_i64(value: i128) -> Result<i64> {
    i64::try_from(value).map_err(|_| hurray_core::Error::AddressOverflow.into())
}

/// How long a run the two layouts can move as one copy, decided once per plan.
///
/// The decision is a property of the two addressing forms and the last axis's strides, so
/// asking it per element is waste — and it is the per-element waste that showed up as a
/// measured regression on the pre-existing affine path, where no run is possible at all
/// and every question had a foregone answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Runs {
    /// One element at a time: at least one side cannot advance the last axis by one
    /// element, so no copy can span two.
    Single,
    /// The whole remaining last axis, with no further checking: both sides are affine with
    /// a unit stride on it, so the run is bounded only by the cover.
    WholeLastAxis,
    /// Measured per index, because a side's run length varies along the axis — a tiled
    /// layout is contiguous inside a tile and jumps at its boundary.
    Measured,
}

/// One side's addressing, resolved for the length of one run loop.
///
/// This hoists [`Addressing`]'s match out of the per-element path. The form is a property
/// of the plan, so a loop that re-examined it per element paid for a decision already
/// made — measured at **+12%** on a 4 MiB row-major → column-major conversion, which is
/// the path that existed before the non-affine layouts did and must not get slower for
/// them. The arithmetic and its proof are unchanged: a `Walk` is
/// [`Addressing::offset`] with the variant already chosen.
trait Walk {
    /// The offset of `idx` from the layout's base, in address units.
    fn offset(&self, idx: &[u64]) -> i64;
}

/// The affine pair, which is every conversion within the row-major / column-major /
/// strided family.
struct AffineWalk<'a>(&'a [i64]);

impl Walk for AffineWalk<'_> {
    #[inline]
    fn offset(&self, idx: &[u64]) -> i64 {
        idx.iter()
            .zip(self.0.iter())
            .fold(0i64, |acc, (&i, &unit_stride)| acc + i as i64 * unit_stride)
    }
}

/// Any other pair, dispatched per element as before — a table lookup or a curve
/// evaluation dwarfs the match in front of it.
struct AnyWalk<'a>(&'a Addressing);

impl Walk for AnyWalk<'_> {
    #[inline]
    fn offset(&self, idx: &[u64]) -> i64 {
        self.0.offset(idx)
    }
}

/// What the per-element leaf does, which is the one thing a conversion's four paths
/// differ in.
///
/// A sum type rather than two `Option` fields, so that "a cast *and* a dequantization" is
/// unrepresentable: a quantized tensor's storage type is not its logical type, so reading
/// it as a value is the dequantization and never a cast of the stored integer.
#[derive(Debug, Clone)]
pub(crate) enum Work {
    /// The bytes — or bits — move unchanged, and only their addresses differ.
    Move,
    /// Each element is decoded, converted and re-encoded
    /// (`element-types.md § Conversion Arithmetic`).
    Cast(Cast),
    /// Each stored quantum is read as the value its quantization scheme says it stands
    /// for (`quantization.md`).
    Dequantize(Dequant),
    /// Each value is encoded as the quantum its target scheme's parameters scale
    /// (ADR-044 § 15).
    Quantize(Quant),
}

impl Work {
    /// The element width the output is written in, given the source's.
    pub(crate) fn dst_width(&self, src_width: ElementWidth) -> ElementWidth {
        match self {
            Work::Move => src_width,
            Work::Cast(cast) => cast.dst_storage().width(),
            Work::Dequantize(dequant) => dequant.dst_storage().width(),
            Work::Quantize(quant) => quant.dst_storage().width(),
        }
    }

    /// Whether every element keeps its exact value, which is what decides whether the
    /// source's statistics survive (ADR-044 § 7).
    pub(crate) fn is_exact(&self) -> bool {
        match self {
            Work::Move => true,
            Work::Cast(cast) => cast.is_exact(),
            Work::Dequantize(dequant) => dequant.is_exact(),
            Work::Quantize(quant) => quant.is_exact(),
        }
    }

    /// Whether the output bytes are the source's, which is what makes an alias possible.
    pub(crate) fn moves_bytes_unchanged(&self) -> bool {
        matches!(self, Work::Move)
    }

    /// Whether an element's value depends on **where** it is as well as on what it stores.
    ///
    /// True only for a dequantization whose scheme keeps its parameters in buffers: the
    /// scale and zero point are selected by the logical index, so two indices sharing one
    /// stored quantum need not share a value. A move, a cast and a per-tensor
    /// dequantization are functions of the stored element alone, which is what lets
    /// [`Remap::collapsed_axes`] treat a broadcast source as a single value along the axis
    /// it broadcasts.
    pub(crate) fn value_depends_on_index(&self) -> bool {
        match self {
            Work::Move | Work::Cast(_) => false,
            Work::Dequantize(dequant) => dequant.value_depends_on_index(),
            // A quantization's parameters are selected by the index for every scheme but
            // per-tensor affine, exactly as a dequantization's are — and the consequence
            // runs the other way: two source elements with the same value quantize to
            // different quanta in different blocks, so collapsing an axis over them is not
            // value-preserving either.
            Work::Quantize(quant) => quant.value_depends_on_index(),
        }
    }
}

/// What a survey reads per element, with the work kind already resolved.
///
/// The same hoist [`Walk`] makes for an address: the form is a property of the plan, and a
/// survey over a large tensor should not re-examine it per element.
#[derive(Clone, Copy)]
enum Probe<'a> {
    /// A cast's or a quantization's gate tests the **source's** stored bits, one test per
    /// component.
    Stored(crate::cast::Storage, u32),
    /// A dequantization's gate tests the value its formula computed.
    Dequantize(&'a Dequant),
}

impl Probe<'_> {
    /// Components per element: 2 for a complex cast, 1 otherwise — a quantized tensor is
    /// never complex, no scheme admitting a complex storage type.
    const fn components(self) -> u32 {
        match self {
            Probe::Stored(_, components) => components,
            Probe::Dequantize(_) => 1,
        }
    }
}

/// A planned element move between two affine-strided layouts of one tensor.
#[derive(Debug, Clone)]
pub(crate) struct Remap {
    /// Full logical dimensions — the space the source is read over.
    dims: Vec<u64>,
    /// `dims` with every target-broadcast axis clamped to 1: the *output* cover.
    ///
    /// A zero target stride means many logical indices share one output element, so
    /// iterating `dims` would write the same bytes repeatedly and break § 6's
    /// disjointness invariant. Iterating the cover writes each output element once, and
    /// the survey is what establishes that the discarded indices carried the same value.
    out_dims: Vec<u64>,
    /// Element strides of the two layouts, `Some` only for the affine family.
    ///
    /// The addressing itself lives in the two geometries; these are kept because two
    /// questions are about the strides themselves rather than about an address: which
    /// axes the target broadcasts, and whether the target is *proved* to address every
    /// element distinctly. Both are affine-only — a zero stride is the only broadcast
    /// mechanism the format has, and the other dense layouts are injective by
    /// construction.
    src_strides: Option<Vec<i64>>,
    dst_strides: Option<Vec<i64>>,
    src: Geometry,
    dst: Geometry,
    /// What the leaf does to each element.
    ///
    /// Anything but [`Work::Move`] is what makes the two sides' element widths differ —
    /// `float32` to `float4_e2m1` reads 32-bit byte ranges and writes 4-bit fields, and a
    /// dequantization reads `int4` quanta and writes `float32` — and each side's width
    /// lives in the [`Geometry`] that was *proved* with it, so there is one place per side
    /// to read it from. A path that assumes the two equal says which it uses.
    work: Work,
    /// Elements in the output cover.
    total: u64,
    /// Elements one work item covers.
    item_elements: u64,
    item_count: usize,
    /// The run policy, decided once (see [`Runs`]).
    runs: Runs,
}

impl Remap {
    /// Builds the recipe, refusing any conversion whose addresses cannot be computed
    /// safely, or whose destination is not *proved* to address every element distinctly.
    pub(crate) fn new(
        shape: &Shape,
        src_strides: Option<Vec<i64>>,
        dst_strides: Option<Vec<i64>>,
        work: Work,
        src: Geometry,
        dst: Geometry,
    ) -> Result<Self> {
        let dims = shape.dims().to_vec();
        // The output cover: a broadcast axis is collapsed to one element, because the
        // conversion writes each repeat once. `d.min(1)` rather than `1`, so that an axis
        // which is *both* broadcast and empty stays empty — clamping a zero extent up to
        // one would invent an index space for a tensor that has none, and the distinctness
        // check below would then rule on indices that cannot exist.
        let out_dims: Vec<u64> = match &dst_strides {
            Some(strides) => dims
                .iter()
                .zip(strides.iter())
                .map(|(&d, &s)| if s == 0 { d.min(1) } else { d })
                .collect(),
            // A tiled, Morton or Hilbert target cannot broadcast: the mechanism is a zero
            // stride, and none of the three has strides at all.
            None => dims.clone(),
        };

        // The invariant everything else here rests on: distinct indices of the cover must
        // address distinct output elements. Checked on the *cover* rather than on `dims`,
        // because a broadcast axis is deliberately collapsed to one element before this
        // point — that axis aliases by design, and the survey is what makes it sound.
        //
        // Without this check a target like `Strided([1, 1])` over shape `[2, 2]` is
        // accepted: it has no zero stride, yet [0,1] and [1,0] address the same element.
        // Serially that silently overwrites a value the conversion promised to preserve;
        // in parallel the two writes can land in different work items, which is a data
        // race through a raw pointer.
        require_distinct(dst_strides.as_ref(), &out_dims)?;

        // An empty tensor has an empty cover: `total` is 0 and no item is generated.
        let total = if dims.contains(&0) {
            0
        } else {
            out_dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or(hurray_core::Error::AddressOverflow)?
        };
        // A packed destination is **one** work item, whatever its size. Two elements can
        // share a byte, so writing one is a read-modify-write of a byte a second item
        // could hold elements in: `parallel.rs`'s step 3 — distinct elements occupy
        // disjoint byte ranges — is false for packed elements, and the partition is where
        // that is answered rather than in the write path. One item makes the disjointness
        // invariant hold with nothing to overlap, needs no lock, no atomic and no
        // temporary buffer, and `work_item_count` reports it, so a caller sees the serial
        // execution instead of discovering it. A partition that gives each worker whole
        // destination *bytes* — the right ownership unit here — needs planned traversal
        // and is #296.
        // Keyed on the **destination**: what a work item must own is the bytes it writes,
        // and a packed source read by two items is no more a conflict than a broadcast
        // source read by a hundred.
        let item_elements = match dst.width {
            ElementWidth::Packed(_) => total.max(1),
            ElementWidth::Bytes(bytes) => (TARGET_ITEM_BYTES / bytes.max(1)).max(1),
        };
        let items = total.div_ceil(item_elements);
        let item_count = usize::try_from(items).map_err(|_| Error::BeyondHostLimit {
            what: "the work-item count",
            value: i128::from(items),
            limit: usize::MAX as i128,
        })?;
        // A cast or a dequantization is per-element work — decode, convert, encode — so
        // there is no byte range for a bulk copy to span, whatever the two layouts do.
        let runs = if work.moves_bytes_unchanged() {
            run_policy(&src, &dst, out_dims.len(), src.width)
        } else {
            Runs::Single
        };
        Ok(Self {
            dims,
            out_dims,
            src_strides,
            dst_strides,
            src,
            dst,
            work,
            total,
            item_elements,
            item_count,
            runs,
        })
    }

    /// What the per-element leaf does, which the plan decided and two of its answers —
    /// fidelity and aliasing — are read back from.
    pub(crate) fn work(&self) -> &Work {
        &self.work
    }

    /// This remap with a different leaf, which is how a survey installs the parameters a
    /// derived quantization could not have at plan time.
    ///
    /// Sound only because the two leaves agree on everything the addressing was *proved*
    /// with: a quantization's element widths come from its encoding, which the survey does
    /// not touch, so both geometries remain the ones `Remap::new` checked. A leaf that
    /// changed either width would need a new plan, not a new leaf.
    pub(crate) fn with_work(mut self, work: Work) -> Self {
        debug_assert_eq!(
            work.dst_width(self.src.width).scale(),
            self.dst.width.scale(),
            "a leaf swapped for one with a different destination width"
        );
        self.work = work;
        self
    }

    /// What a survey must establish about this remap's values, or `None` when there is
    /// nothing to establish.
    pub(crate) fn gate(&self) -> Option<Gate> {
        // An empty tensor holds no value that could be a NaN or out of range, so there is
        // nothing to establish and the plan is ready — the same reason `collapsed_axes`
        // gives for the repetition question. A survey over no elements would pass;
        // answering `NeedsSurvey` would make a caller pay for a pass to learn that.
        if self.total == 0 {
            return None;
        }
        match &self.work {
            Work::Move => None,
            Work::Cast(cast) => cast.gate(),
            Work::Dequantize(dequant) => dequant.gate(),
            Work::Quantize(quant) => Some(quant.gate()),
        }
    }

    pub(crate) fn item_count(&self) -> usize {
        self.item_count
    }

    /// The axes this remap collapses: a real source axis mapped onto a single output
    /// element. Empty unless the target broadcasts an axis whose source values are not
    /// already known to repeat.
    ///
    /// # Why the source's addressing form is not the question
    ///
    /// Whether collapsing an axis preserves the logical value depends on the *values* the
    /// source holds along it, never on how the source addresses them. Only the **target**
    /// needs a stride vector here — a zero stride is the whole collapse mechanism, and no
    /// other layout has one — while the source's form matters for exactly one shortcut:
    /// an affine source with a zero stride on the same axis stores one *element* there,
    /// and where an element's value is a function of that element alone, one element is
    /// one value. Every other source addresses each index distinctly, so only the data can
    /// say whether the values repeat, and the axis goes to the survey.
    ///
    /// # The shortcut has been wrong twice, both times the same way
    ///
    /// Each time, something that identifies *storage* was read as if it identified
    /// *values*:
    ///
    /// - Reading the shortcut off `src_strides.is_some()` lost values outright: a tiled
    ///   `[[1, 2], [3, 4]]` into a target with strides `[0, 1]` planned as `Ready` and
    ///   produced `[[1, 2]]`, discarding 3 and 4.
    /// - Applying it to a **dequantization** whose parameters are indexed lost them again:
    ///   a per-channel source with strides `[0, 1]`, quanta `[1, 2]` and scales
    ///   `[1.0, 10.0]` denotes `[[1.0, 2.0], [10.0, 20.0]]`, and collapsing axis 0 silently
    ///   published `[[1.0, 2.0], [1.0, 2.0]]`. One stored quantum, two values — because the
    ///   scale is selected by the index ([`Work::value_depends_on_index`]).
    ///
    /// Both are regression-tested, and the rule the second one forced is the one stated
    /// above: the shortcut needs *one element* **and** a value that depends on nothing
    /// else.
    pub(crate) fn collapsed_axes(&self) -> Vec<u32> {
        // An empty tensor has no values, so there is no repetition to establish — and the
        // canonical strides of a shape with a zero extent carry a zero stride that is an
        // artefact of that extent rather than a broadcast.
        if self.total == 0 {
            return Vec::new();
        }
        // No stride vector, no zero stride, no collapse: a tiled, Morton or Hilbert target
        // addresses every index of the cover distinctly.
        let Some(dst) = &self.dst_strides else {
            return Vec::new();
        };
        dst.iter()
            .enumerate()
            .filter(|&(k, &dst)| dst == 0 && self.dims[k] > 1)
            .filter(|&(k, _)| match &self.src_strides {
                // The one source that needs no survey: it broadcasts the same axis, so it
                // holds a single stored element along it — and where an element's value is
                // a function of that element alone, one element is one value.
                //
                // Which is **not** so for a dequantization whose scheme keeps its
                // parameters in buffers: the scale is selected by the logical index, so a
                // single stored quantum broadcast along an axis stands for a different
                // value at every channel or block along it. Taking the shortcut there
                // silently wrote one of those values for all of them. Such an axis is
                // surveyed like any other, and `verify_repetition` compares the values —
                // which agree exactly when the parameters make them agree, as for an
                // all-zero block or equal scales.
                Some(src) => src[k] != 0 || self.work.value_depends_on_index(),
                None => true,
            })
            .map(|(k, _)| k as u32)
            .collect()
    }

    /// How many elements from `idx` the two layouts can move as one copy: the length of
    /// the run on the last axis over which **both** advance by exactly one element.
    ///
    /// One means a single element. The cap is what keeps a bulk copy inside one run of the
    /// cover, which is the bound that licenses it (maintenance rule 2 on this module).
    #[inline]
    fn run_len(&self, idx: &[u64], remaining: u64) -> u64 {
        if self.runs == Runs::Single {
            return 1;
        }
        // Non-empty whenever a run is possible: `run_policy` answers `Single` for rank 0.
        let last = idx.len() - 1;
        let limit = remaining.min(self.out_dims[last] - idx[last]);
        if self.runs == Runs::WholeLastAxis {
            return limit;
        }
        // One width, because a run is only ever measured where the two sides share it:
        // `run_policy` answers `Single` for every cast.
        let eb = self.src.width.scale() as i64;
        let (src, dst) = (self.src.addressing(), self.dst.addressing());
        // Two tables: walk them together, so neither side's scan outruns the answer.
        if let (
            Addressing::Separable {
                unit_tables: source,
            },
            Addressing::Separable {
                unit_tables: target,
            },
        ) = (src, dst)
        {
            return joint_unit_run(&source[last], &target[last], idx[last], limit, eb);
        }
        // One table at most: ask the constant-time side first, and its answer becomes the
        // scan's limit. See `Addressing::scans` for why the order is load-bearing.
        let (first, second) = if src.scans() { (dst, src) } else { (src, dst) };
        let run = limit.min(first.unit_run(last, idx[last], limit, eb));
        if run == 1 {
            return 1;
        }
        run.min(second.unit_run(last, idx[last], run, eb))
    }

    /// Runs work items `items`, moving elements from `src` into `dst`.
    ///
    /// The element width and both addressing forms are matched **here**, once, and the
    /// loop that follows is monomorphic in them (see [`Walk`]). Resolving either per
    /// element is what the 2a measurement showed costs a path it has no business costing.
    pub(crate) fn run_items<D: DestinationBytes>(
        &self,
        src: &[&[u8]],
        dst: &mut D,
        items: Range<usize>,
    ) -> RunReport {
        match (self.src.addressing(), self.dst.addressing()) {
            (
                Addressing::Affine {
                    unit_strides: source,
                },
                Addressing::Affine {
                    unit_strides: target,
                },
            ) => self.dispatch(src, dst, items, AffineWalk(source), AffineWalk(target)),
            (source, target) => self.dispatch(src, dst, items, AnyWalk(source), AnyWalk(target)),
        }
    }

    /// Picks the loop for the plan's element width: a byte copy, or a bit-field move.
    #[inline]
    fn dispatch<D: DestinationBytes, S: Walk, T: Walk>(
        &self,
        src: &[&[u8]],
        dst: &mut D,
        items: Range<usize>,
        src_walk: S,
        dst_walk: T,
    ) -> RunReport {
        // The data buffer is index 0 for every dense layout, which is all this version
        // plans (`quantization.md § Buffer Table Placement Rules` rule 1); the rest of the
        // table is a quantization scheme's parameters, which only that path reads.
        let data = src[0];
        match (&self.work, self.src.width) {
            (Work::Cast(cast), _) => self.cast_items(data, dst, items, cast, src_walk, dst_walk),
            (Work::Dequantize(dequant), _) => {
                self.dequant_items(src, dst, items, dequant, src_walk, dst_walk)
            }
            (Work::Quantize(quant), _) => {
                self.quant_items(data, dst, items, quant, src_walk, dst_walk)
            }
            (Work::Move, ElementWidth::Bytes(_)) => {
                self.copy_items(data, dst, items, src_walk, dst_walk)
            }
            (Work::Move, ElementWidth::Packed(width)) => {
                self.move_packed_items(data, dst, items, width, src_walk, dst_walk)
            }
        }
    }

    /// The packed move loop: one element at a time, each a bit-field read and write.
    ///
    /// No run batching here, by decision rather than by omission — see [`run_policy`],
    /// which answers [`Runs::Single`] for every packed plan.
    fn move_packed_items<D: DestinationBytes, S: Walk, T: Walk>(
        &self,
        src: &[u8],
        dst: &mut D,
        items: Range<usize>,
        width: SubByteWidth,
        src_walk: S,
        dst_walk: T,
    ) -> RunReport {
        let Some((start, end)) = self.item_bounds(&items) else {
            return RunReport::default();
        };
        let mut idx = vec![0u64; self.out_dims.len()];
        self.decode(start, &mut idx);
        let mut elements = 0u64;
        for _ in start..end {
            let src_bit = address_with(&src_walk, &self.src, &idx) as u64;
            let dst_bit = address_with(&dst_walk, &self.dst, &idx) as u64;
            packed::write(dst, dst_bit, width, packed::read(src, src_bit, width));
            self.advance(&mut idx, 1);
            elements += 1;
        }
        // Once, after the moves, and only for the item range that runs to the end of the
        // partition — which for a packed destination is the only range there is. An empty
        // tensor never reaches here: `item_bounds` returns `None` for it.
        if items.end >= self.item_count {
            packed::clear_tail(dst, self.dst.extent(), self.dst.padded_end());
        }
        RunReport::new(elements, self.dst.width.volume_bytes(elements))
    }

    /// The cast loop: one element at a time, read as a value and written back encoded.
    ///
    /// The fourth path (maintenance rule 3), and the only one whose leaf is arithmetic
    /// rather than a move. It keeps every obligation the others have — each address comes
    /// from [`address_with`], and nothing spans a run — and adds none: a cast is
    /// total once the plan's survey has passed, so this cannot fail part-way through a
    /// destination.
    fn cast_items<D: DestinationBytes, S: Walk, T: Walk>(
        &self,
        src: &[u8],
        dst: &mut D,
        items: Range<usize>,
        cast: &Cast,
        src_walk: S,
        dst_walk: T,
    ) -> RunReport {
        let Some((start, end)) = self.item_bounds(&items) else {
            return RunReport::default();
        };
        let (from, to) = (cast.src_storage(), cast.dst_storage());
        let components = cast.components();
        let mut idx = vec![0u64; self.out_dims.len()];
        self.decode(start, &mut idx);
        let mut elements = 0u64;
        for _ in start..end {
            let src_at = address_with(&src_walk, &self.src, &idx);
            let dst_at = address_with(&dst_walk, &self.dst, &idx);
            for component in 0..components {
                let bits = from.read(src, src_at, component);
                to.write(dst, dst_at, component, cast.convert(bits));
            }
            self.advance(&mut idx, 1);
            elements += 1;
        }
        // A packed destination's final group keeps the same obligation it has for a move:
        // its unused tail bits MUST be zero. One work item covers a packed destination, so
        // this runs once (`Remap::new`).
        if self.dst.width.packed().is_some() && items.end >= self.item_count {
            packed::clear_tail(dst, self.dst.extent(), self.dst.padded_end());
        }
        RunReport::new(elements, self.dst.width.volume_bytes(elements))
    }

    /// The dequantization loop: one element at a time, each a stored quantum read, scaled
    /// by its scheme's parameters, and written as a float.
    ///
    /// The fifth path (maintenance rule 3). It keeps every obligation the others have —
    /// each address comes from [`address_with`], and nothing spans a run — and the
    /// parameter reads add one of their own, discharged before the loop rather than in it:
    /// `Dequant::validate_params` has bounded every parameter array against the buffers
    /// this run was handed (`ReadyPlan::validate_inputs`).
    fn dequant_items<D: DestinationBytes, S: Walk, T: Walk>(
        &self,
        src: &[&[u8]],
        dst: &mut D,
        items: Range<usize>,
        dequant: &Dequant,
        src_walk: S,
        dst_walk: T,
    ) -> RunReport {
        let Some((start, end)) = self.item_bounds(&items) else {
            return RunReport::default();
        };
        let data = src[0];
        let mut idx = vec![0u64; self.out_dims.len()];
        self.decode(start, &mut idx);
        let mut elements = 0u64;
        for _ in start..end {
            let src_at = address_with(&src_walk, &self.src, &idx);
            let dst_at = address_with(&dst_walk, &self.dst, &idx);
            dequant.write(dst, dst_at, dequant.value(data, src, src_at, &idx));
            self.advance(&mut idx, 1);
            elements += 1;
        }
        // A packed destination — `float4_e2m1` or either `float6` — keeps the same
        // obligation it has for a move: its unused tail bits MUST be zero. One work item
        // covers a packed destination, so this runs once (`Remap::new`).
        if self.dst.width.packed().is_some() && items.end >= self.item_count {
            packed::clear_tail(dst, self.dst.extent(), self.dst.padded_end());
        }
        RunReport::new(elements, self.dst.width.volume_bytes(elements))
    }

    /// The quantization loop: one element at a time, each read as a value, divided by the
    /// parameters its slot carries, and written as a quantum.
    ///
    /// The sixth path (maintenance rule 3). It keeps every obligation the others have —
    /// each address comes from [`address_with`], and nothing spans a run — and the
    /// parameters add none of their own: they are carried **by value** in the plan rather
    /// than read from a buffer, so there is no array to bound and no input to validate.
    /// What it does add is a count: an element whose quantum left the storage range was
    /// clamped to reach it, and ADR-044 § 9 makes that observable instead of preventable.
    fn quant_items<D: DestinationBytes, S: Walk, T: Walk>(
        &self,
        src: &[u8],
        dst: &mut D,
        items: Range<usize>,
        quant: &Quant,
        src_walk: S,
        dst_walk: T,
    ) -> RunReport {
        let Some((start, end)) = self.item_bounds(&items) else {
            return RunReport::default();
        };
        let mut idx = vec![0u64; self.out_dims.len()];
        self.decode(start, &mut idx);
        let mut elements = 0u64;
        let mut saturated = 0u64;
        for _ in start..end {
            let src_at = address_with(&src_walk, &self.src, &idx);
            let dst_at = address_with(&dst_walk, &self.dst, &idx);
            let quantized = quant.quantize(quant.read(src, src_at), &idx);
            quant.write(dst, dst_at, quantized.bits);
            saturated += u64::from(quantized.saturated);
            self.advance(&mut idx, 1);
            elements += 1;
        }
        // A packed destination — `int4`/`uint4` storage, NF4's `uint4`, or MXFP's
        // `float4_e2m1` and `float6` pair — keeps the same obligation it has for a move:
        // its unused tail bits MUST be zero. One work item covers a packed destination, so
        // this runs once (`Remap::new`).
        if self.dst.width.packed().is_some() && items.end >= self.item_count {
            packed::clear_tail(dst, self.dst.extent(), self.dst.padded_end());
        }
        RunReport::quantized(elements, self.dst.width.volume_bytes(elements), saturated)
    }

    /// What the data holds, per parameter slot, for a quantization whose parameters this
    /// crate derives rather than the caller supplying them.
    ///
    /// A survey by ADR-044 § 4's definition: it reads payload bytes and produces facts,
    /// never a tensor. The facts are a minimum and a maximum per slot, both associative,
    /// so the answer does not depend on how the work was partitioned — unlike the moments
    /// a statistics survey accumulates (§ 7).
    ///
    /// Reads the **cover**, as [`Remap::verify_representable`] does: an index a broadcast
    /// collapse discards is not written, so a parameter derived from it would describe an
    /// element the output does not have.
    pub(crate) fn survey_ranges(&self, src: &[&[u8]], encoding: &Encoding) -> Result<Values> {
        let slots = encoding.slot_count();
        // One entry per slot, which is a function of the shape rather than of the data —
        // and a shape may declare more slots than this host can hold an array for.
        let mut ranges = vec![ValueRange::EMPTY; encoding.slot_entries()?];
        let data = src[0];
        let mut idx = vec![0u64; self.out_dims.len()];
        for flat in 0..self.total {
            self.decode(flat, &mut idx);
            let at = address_of(&self.src, &idx);
            let slot = encoding.slot(&idx);
            debug_assert!(slot < slots, "a slot outside the scheme's parameter count");
            // The **narrowed** value, which is the one the arithmetic will divide: ADR-044
            // § 15 narrows a wider source to `float32` before the division, and deriving a
            // scale from the `float64` the buffer holds reasons in a different domain from
            // the run. That refused a conforming NF4 encoding of a `float64` just above
            // `float32`'s largest finite magnitude — a value the carrier gate accepts,
            // because it narrows finitely (finding Q336-13). The gate has already refused
            // anything this narrowing would turn non-finite, so nothing is lost here.
            ranges[slot as usize].update(encoding.carrier_value(data, at));
        }
        encoding.derive(&ranges)
    }

    /// The half-open range of cover elements work items `items` covers, or `None` when
    /// that range is empty.
    #[inline]
    fn item_bounds(&self, items: &Range<usize>) -> Option<(u64, u64)> {
        let start = (items.start as u64)
            .saturating_mul(self.item_elements)
            .min(self.total);
        let end = (items.end as u64)
            .saturating_mul(self.item_elements)
            .min(self.total);
        (start < end).then_some((start, end))
    }

    /// The copy loop, with both sides' addressing already resolved.
    fn copy_items<D: DestinationBytes, S: Walk, T: Walk>(
        &self,
        src: &[u8],
        dst: &mut D,
        items: Range<usize>,
        src_walk: S,
        dst_walk: T,
    ) -> RunReport {
        let Some((start, end)) = self.item_bounds(&items) else {
            return RunReport::default();
        };
        let eb = self.src.width.scale() as usize;
        let mut idx = vec![0u64; self.out_dims.len()];
        self.decode(start, &mut idx);
        let mut remaining = end - start;
        let mut elements = 0u64;
        while remaining > 0 {
            // A run of `n` elements that is contiguous in both layouts is one copy.
            let n = self.run_len(&idx, remaining);
            let src_at = address_with(&src_walk, &self.src, &idx);
            let dst_at = address_with(&dst_walk, &self.dst, &idx);
            let len = n as usize * eb;
            debug_assert!(
                src_at + len <= self.src.extent as usize && src_at + len <= src.len(),
                "source address outside the geometry proved at plan time"
            );
            debug_assert!(
                dst_at + len <= self.dst.extent as usize,
                "destination address outside the geometry proved at plan time"
            );
            dst.write_at(dst_at, &src[src_at..src_at + len]);
            self.advance(&mut idx, n);
            remaining -= n;
            elements += n;
        }
        RunReport::new(elements, self.dst.width.volume_bytes(elements))
    }

    /// Establishes that the data repeats along every collapsed axis, which is what makes
    /// collapsing one value-preserving (ADR-044 § 14b).
    ///
    /// Reads the whole source: the claim is about every element, and a sampled check
    /// would make the conversion's exactness a probability.
    pub(crate) fn verify_repetition(&self, src: &[&[u8]]) -> Result<()> {
        let collapsed = self.collapsed_axes();
        if collapsed.is_empty() {
            return Ok(());
        }
        let full_total = self
            .dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or(hurray_core::Error::AddressOverflow)?;
        let mut idx = vec![0u64; self.dims.len()];
        for flat in 0..full_total {
            decode_into(flat, &self.dims, &mut idx);
            // The element the collapsed layout keeps is the one at index 0 on every
            // collapsed axis; every other index along those axes must match it.
            let Some(&dim) = collapsed.iter().find(|&&d| idx[d as usize] != 0) else {
                continue;
            };
            let kept: Vec<u64> = idx
                .iter()
                .enumerate()
                .map(|(k, &i)| {
                    if collapsed.contains(&(k as u32)) {
                        0
                    } else {
                        i
                    }
                })
                .collect();
            let a = address_of(&self.src, &idx);
            let b = address_of(&self.src, &kept);
            let data = src[0];
            // Compared as the storage the element occupies, in whichever unit the plan
            // addresses: a byte range, or the bit field itself. Comparing a packed
            // element's *byte* would compare its neighbours too, and two elements whose
            // bytes differ can still repeat.
            //
            // A quantized source is the exception, and comparing its bytes would be wrong:
            // two elements in different blocks carry different scales, so equal quanta are
            // not equal values and unequal quanta can be. The comparison is over the
            // dequantized values, bitwise — which keeps a repeated NaN repeating, as the
            // byte comparison does for every other source.
            let repeats = match (&self.work, self.src.width) {
                (Work::Dequantize(dequant), _) => logically_equal(
                    dequant.value(data, src, a, &idx),
                    dequant.value(data, src, b, &kept),
                ),
                // A move or a cast compares **encodings**, which `data-model.md`
                // § Logical Value and Logical Equality makes *stronger* than logical
                // equality: two NaNs with different payloads are one value and two
                // encodings, so a collapse whose discarded elements differ only in a NaN's
                // payload or sign is refused although it would have been value-preserving.
                // Conservative in the safe direction — a refusal, never a wrong value —
                // and the remedy needs the source's value form here, which a `Remap`
                // does not carry ([#322](https://github.com/pgillet/hurray/issues/322)).
                // The dequantization arm above is exact because it has the value already.
                (_, ElementWidth::Bytes(bytes)) => {
                    let eb = bytes as usize;
                    data[a..a + eb] == data[b..b + eb]
                }
                (_, ElementWidth::Packed(width)) => {
                    packed::read(data, a as u64, width) == packed::read(data, b as u64, width)
                }
            };
            if !repeats {
                return Err(Error::RepetitionNotHeld {
                    dim,
                    index: idx.clone(),
                });
            }
        }
        Ok(())
    }

    /// Establishes that the data holds no value the target cannot represent — a NaN or an
    /// infinity a float target lacks, or a value outside an integer target's range —
    /// which is what makes a cast into such a target admissible at all (ADR-044 § 15).
    ///
    /// One traversal for both questions: the [`Gate`] carries the predicate, so the two
    /// kinds of refusal differ in what they report and not in how the cover is walked.
    ///
    /// Reads the **cover** — the elements the conversion actually converts — rather than
    /// the full index space: an index a broadcast collapse discards is not written, and
    /// `verify_repetition` is what establishes that it carried the kept value anyway.
    pub(crate) fn verify_representable(&self, src: &[&[u8]]) -> Result<()> {
        // What the gate's predicate is handed, resolved once: a cast's gate tests the
        // *stored* bits, and a dequantization's tests the value its formula computed — as
        // the `float32` bits of that value, which is the form `Dequant::gate` built the
        // predicate for. A move has no gate and returns here rather than inside the loop,
        // which is what keeps the match below total without an unreachable arm.
        let probe = match &self.work {
            Work::Move => return Ok(()),
            Work::Cast(cast) => Probe::Stored(cast.src_storage(), cast.components()),
            Work::Dequantize(dequant) => Probe::Dequantize(dequant),
            // The gate is about the source values a quantization refuses to encode, which
            // are read exactly as a cast's are.
            Work::Quantize(quant) => Probe::Stored(quant.src_storage(), 1),
        };
        let Some(gate) = self.gate() else {
            return Ok(());
        };
        let data = src[0];
        let mut idx = vec![0u64; self.out_dims.len()];
        for flat in 0..self.total {
            self.decode(flat, &mut idx);
            let at = address_of(&self.src, &idx);
            for component in 0..probe.components() {
                let bits = match probe {
                    Probe::Stored(storage, _) => storage.read(data, at, component),
                    Probe::Dequantize(dequant) => {
                        u64::from((dequant.value(data, src, at, &idx) as f32).to_bits())
                    }
                };
                let Some(refused) = gate.refuse(bits) else {
                    continue;
                };
                return Err(match refused {
                    Refused::OutOfRange(value) => Error::IntegerOutOfRange {
                        value,
                        index: idx.clone(),
                    },
                    Refused::BeyondCarrier(value) => Error::QuantizationValueBeyondCarrier {
                        value,
                        index: idx.clone(),
                    },
                    Refused::Nan | Refused::Infinite => Error::NonFiniteNotRepresentable {
                        found: if refused == Refused::Nan {
                            "a NaN"
                        } else {
                            "an infinity"
                        },
                        index: idx.clone(),
                    },
                });
            }
        }
        Ok(())
    }

    #[inline]
    fn decode(&self, flat: u64, idx: &mut [u64]) {
        decode_into(flat, &self.out_dims, idx);
    }

    #[inline]
    fn advance(&self, idx: &mut [u64], by: u64) {
        advance_index(idx, &self.out_dims, by);
    }
}

/// Advances `idx` by `by` positions of the row-major enumeration of `dims`.
///
/// Shared with the sparse engine's fill, which walks the same enumeration over the same
/// kind of index — one copy, so that "the next index" means one thing in this crate.
#[inline]
pub(crate) fn advance_index(idx: &mut [u64], dims: &[u64], by: u64) {
    if idx.is_empty() {
        return;
    }
    let mut k = idx.len() - 1;
    idx[k] += by;
    while idx[k] >= dims[k] {
        idx[k] = 0;
        if k == 0 {
            return;
        }
        k -= 1;
        idx[k] += 1;
    }
}

/// The address of logical index `idx` in one of the two tensors, in the plan's unit.
///
/// # Why plain `int64` arithmetic cannot overflow here
///
/// [`Addressing::offset`] sums one term `t_k` per axis — a stride product, a table
/// entry, or, for Hilbert, a single term for the whole index. Each `t_k` lies in the
/// range [`Addressing::extremes`] reported for that axis, and `extremes` accumulated
/// those ranges into `low` and `high` **clamped past zero**: `low` holds only terms at
/// most `0`, `high` only terms at least `0`. [`geometry`] then refused the conversion
/// unless `base + low` and `base + high + scale` both fit in `[0, isize::MAX]` — in
/// whichever unit the plan addresses, which is what bounds a packed plan's span in
/// bits (see [`ADDRESSABLE_LIMIT`]).
///
/// Because of the clamping, dropping any subset of terms keeps a sum inside
/// `[low, high]`. Every *partial* sum this function forms is such a subset, so the
/// running total stays in `[low, high]` and the result in
/// `[lowest, addressed_end) ⊆ [0, isize::MAX]`. No intermediate value can leave
/// `int64`, the result is non-negative, and the cast to `usize` is lossless on both
/// 32- and 64-bit hosts.
///
/// The `idx[k] as i64` cast is lossless for the same reason: [`geometry`] refused the
/// conversion unless every `dims[k] - 1` fits in `int64`, and `idx[k]` never exceeds
/// it.
///
/// The `debug_assert` is a check of that reasoning, not the reason it holds.
#[inline]
pub(crate) fn address_of(geometry: &Geometry, idx: &[u64]) -> usize {
    address_with(&AnyWalk(geometry.addressing()), geometry, idx)
}

/// [`address_of`] with the addressing form already chosen. **The** place an
/// address is formed: the proof above is stated for this arithmetic, and a copy
/// of it elsewhere would not be covered by it (maintenance rule 1).
#[inline]
fn address_with<W: Walk>(walk: &W, geometry: &Geometry, idx: &[u64]) -> usize {
    let address = geometry.base + walk.offset(idx);
    debug_assert!(
        address >= geometry.lowest as i64 && (address as u64) < geometry.addressed_end,
        "address {address} outside the proved range [{}, {})",
        geometry.lowest,
        geometry.addressed_end
    );
    address as usize
}

/// Refuses a destination whose addressing does not place every index of `out_dims` at a
/// distinct element.
///
/// The invariant both engines rest on, which is why it lives outside either: a target that
/// maps two indices onto one element loses a value serially, and in parallel two work items
/// can write one byte. Checked on the **cover** rather than on the shape, because a
/// broadcast axis is collapsed to one element before this point — that axis aliases by
/// design, and the survey is what makes it sound.
///
/// Without this check a target like `Strided([1, 1])` over shape `[2, 2]` is accepted: it
/// has no zero stride, yet `[0, 1]` and `[1, 0]` address the same element.
pub(crate) fn require_distinct(dst_strides: Option<&Vec<i64>>, out_dims: &[u64]) -> Result<()> {
    // The two refusals are kept apart because they have different remedies: an
    // aliasing target is refused forever, an unproved one only until the proof is
    // stronger. `Distinctness` is exhaustive, so a new verdict would break this match
    // rather than fall silently into the accepting arm.
    let verdict = match dst_strides {
        Some(strides) => strides_provably_distinct(strides, out_dims)?,
        // The other three dense layouts are injective by construction, each for its
        // own reason, and every reason is a precondition `plan` has already enforced:
        //
        // - **tiled** — tiles partition the index space (`floor` and `mod` of the same
        //   tile shape), and `plan` accepts only the variants whose tiles occupy
        //   disjoint `product(tile_shape)`-element slots, which is exactly what
        //   `buffer_element_count` returning `Some` certifies. Within a tile the inner
        //   order is dense, hence injective.
        // - **Morton** — dimension `d` owns code bits `b × rank + d`, a disjoint set
        //   per dimension, so distinct indices differ in some bit of the code. This
        //   needs `shape[k] ≤ 2^morton_bits[k]`, which `validate_against_shape`
        //   enforces in `plan`.
        // - **Hilbert** — the curve is a bijection onto `2^(rank × order)` cells and
        //   every dimension fills it.
        //
        // `the_non_affine_targets_address_every_index_distinctly` checks all three
        // exhaustively, so this comment is an argument with a test behind it.
        None => Distinctness::Distinct,
    };
    match verdict {
        Distinctness::Distinct => {}
        Distinctness::Aliases => {
            return Err(Error::AliasingTarget {
                strides: dst_strides.cloned().unwrap_or_default(),
                dims: out_dims.to_vec(),
            })
        }
        Distinctness::NotProven => {
            return Err(Error::TargetNotProvablyDistinct {
                strides: dst_strides.cloned().unwrap_or_default(),
                dims: out_dims.to_vec(),
            })
        }
    }
    Ok(())
}

/// Whether two dequantized values are **one logical value**, which is what makes
/// collapsing a broadcast axis over them value-preserving.
///
/// Neither `==` nor bit equality, and `data-model.md § Logical Value and Logical Equality`
/// is why both would be wrong:
///
/// - a positive and a negative zero are **distinct** values, which `==` calls equal;
/// - all NaNs are **one** value whatever their sign or payload, which bit equality calls
///   distinct.
///
/// Bits, or both NaN, is exactly the relation that section defines. Whether two NaNs
/// reaching here differ in bits at all is the host's business — this crate's arithmetic
/// drops a NaN's payload, so only its sign can vary, and whether a `float32` multiply
/// preserves that sign is implementation-defined. The rule holds either way, which is the
/// point of stating it over values rather than over encodings.
#[inline]
fn logically_equal(one: f64, other: f64) -> bool {
    one.to_bits() == other.to_bits() || (one.is_nan() && other.is_nan())
}

/// Decodes a flat row-major position into a multi-dimensional index over `dims`.
#[inline]
fn decode_into(mut flat: u64, dims: &[u64], idx: &mut [u64]) {
    for k in (0..dims.len()).rev() {
        idx[k] = flat % dims[k];
        flat /= dims[k];
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use hurray_core::layout::{
        HilbertLayout, LayoutDescriptor, MortonLayout, StridedLayout, TiledLayout,
    };
    use hurray_core::ElementType;

    use super::*;

    /// A whole-byte element of `n` bytes — the unit the pre-packed engine always used.
    fn bytes(n: u64) -> ElementWidth {
        ElementWidth::Bytes(n)
    }

    /// The buffer size of an affine layout, through core's own rule.
    fn affine_elements(dims: &[u64], strides: &[i64]) -> u64 {
        let shape = Shape::new(dims.to_vec()).unwrap();
        LayoutDescriptor::Strided(StridedLayout::new(strides.to_vec()))
            .buffer_element_count(&shape)
            .unwrap()
            .unwrap()
    }

    fn remap(dims: Vec<u64>, src: Vec<i64>, dst: Vec<i64>, width: ElementWidth) -> Remap {
        let scale = width.scale();
        let shape = Shape::new(dims.clone()).unwrap();
        let src_addressing = Addressing::affine(&src, scale).unwrap();
        let dst_addressing = Addressing::affine(&dst, scale).unwrap();
        // A source with a negative stride needs its base placed above its own reach, which
        // is what a real descriptor's `byte_offset` does.
        let reach = if dims.contains(&0) {
            0
        } else {
            src_addressing.extremes(&dims, scale).unwrap().0
        };
        let byte_offset = u64::try_from(-reach).unwrap();
        let source = source_geometry(
            &dims,
            src_addressing,
            byte_offset,
            width,
            Some(affine_elements(&dims, &src)),
        )
        .unwrap();
        let destination = destination_geometry(
            &dims,
            dst_addressing,
            width,
            Some(affine_elements(&dims, &dst)),
            None,
        )
        .unwrap();
        Remap::new(
            &shape,
            Some(src),
            Some(dst),
            Work::Move,
            source,
            destination,
        )
        .unwrap()
    }

    /// A remap between any two dense layouts.
    fn remap_between(
        dims: Vec<u64>,
        source: &LayoutDescriptor,
        target: &LayoutDescriptor,
        width: ElementWidth,
    ) -> Remap {
        let scale = width.scale();
        let shape = Shape::new(dims.clone()).unwrap();
        let elements = |layout: &LayoutDescriptor| layout.buffer_element_count(&shape).unwrap();
        let src_geometry = source_geometry(
            &dims,
            addressing_of(source, &shape, scale),
            0,
            width,
            elements(source),
        )
        .unwrap();
        let dst_geometry = destination_geometry(
            &dims,
            addressing_of(target, &shape, scale),
            width,
            elements(target),
            None,
        )
        .unwrap();
        Remap::new(
            &shape,
            source.dense_element_strides(&shape).unwrap(),
            target.dense_element_strides(&shape).unwrap(),
            Work::Move,
            src_geometry,
            dst_geometry,
        )
        .unwrap()
    }

    /// A remap whose destination is a layout with no stride vector.
    fn remap_into(dims: Vec<u64>, target: &LayoutDescriptor, width: ElementWidth) -> Remap {
        let scale = width.scale();
        let shape = Shape::new(dims.clone()).unwrap();
        let src: Vec<i64> = LayoutDescriptor::RowMajor
            .dense_element_strides(&shape)
            .unwrap()
            .unwrap();
        let dst_addressing = addressing_of(target, &shape, scale);
        let source = source_geometry(
            &dims,
            Addressing::affine(&src, scale).unwrap(),
            0,
            width,
            Some(affine_elements(&dims, &src)),
        )
        .unwrap();
        let destination = destination_geometry(
            &dims,
            dst_addressing,
            width,
            Some(target.buffer_element_count(&shape).unwrap().unwrap()),
            None,
        )
        .unwrap();
        Remap::new(&shape, Some(src), None, Work::Move, source, destination).unwrap()
    }

    /// The addressing of any dense layout, by the same capability order `plan` uses.
    fn addressing_of(layout: &LayoutDescriptor, shape: &Shape, scale: u64) -> Addressing {
        if let Some(strides) = layout.dense_element_strides(shape).unwrap() {
            Addressing::affine(&strides, scale).unwrap()
        } else if let Some(tables) = layout.separable_axis_offsets(shape).unwrap() {
            Addressing::separable(tables, scale).unwrap()
        } else if let LayoutDescriptor::Hilbert(h) = layout {
            Addressing::hilbert(HilbertCoder::new(h, shape).unwrap(), scale).unwrap()
        } else {
            panic!("not a dense layout")
        }
    }

    fn tiled(tile_shape: Vec<u64>, outer: u8, inner: u8) -> LayoutDescriptor {
        LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(tile_shape, outer, inner, None, None, None).unwrap(),
        ))
    }

    /// The geometry contract, over the whole cover rather than over the addresses one run
    /// happens to touch: every address the engine can compute for either tensor lies inside
    /// the range that was proved at plan time, with room for a whole element.
    fn assert_addresses_stay_inside_their_geometry(remap: &Remap) {
        let mut idx = vec![0u64; remap.out_dims.len()];
        let elem = remap.src.width.scale() as usize;
        for flat in 0..remap.total {
            decode_into(flat, &remap.out_dims, &mut idx);
            for (name, geometry) in [("source", &remap.src), ("destination", &remap.dst)] {
                let at = address_of(geometry, &idx);
                assert!(
                    at >= geometry.lowest as usize,
                    "{name} address {at} below the proved low bound {} at {idx:?}",
                    geometry.lowest
                );
                assert!(
                    at + elem <= geometry.addressed_end as usize,
                    "{name} address {at} + {elem} past the proved end {} at {idx:?}",
                    geometry.addressed_end
                );
                assert!(
                    at + elem <= geometry.extent as usize,
                    "{name} address {at} + {elem} outside the buffer extent {} at {idx:?}",
                    geometry.extent
                );
            }
        }
    }

    /// Which layout pairs take which execution path. A new path, or a path that stops being
    /// reachable, shows up here rather than as a quiet loss of coverage (rule 3 in this
    /// module's maintenance notes).
    /// The relation `data-model.md § Logical Value and Logical Equality` defines, checked
    /// directly: the plumbing test for it cannot cover the NaN arm on a host whose
    /// `float32` multiply canonicalises a NaN's sign, and the rule is the same either way.
    #[test]
    fn logical_equality_is_neither_numeric_nor_bitwise() {
        // Distinct values that `==` would call equal.
        assert!(!logically_equal(0.0, -0.0));
        assert!(!logically_equal(-0.0, 0.0));

        // One value that bit equality would call distinct: every NaN, whatever its sign
        // or payload.
        assert!(logically_equal(f64::NAN, -f64::NAN));
        assert!(logically_equal(
            f64::from_bits(0x7FF8_0000_0000_0001),
            f64::from_bits(0xFFF8_0000_DEAD_BEEF)
        ));

        // Everything else is the ordinary answer.
        assert!(logically_equal(0.0, 0.0));
        assert!(logically_equal(-0.0, -0.0));
        assert!(logically_equal(1.5, 1.5));
        assert!(logically_equal(f64::INFINITY, f64::INFINITY));
        assert!(!logically_equal(f64::INFINITY, f64::NEG_INFINITY));
        assert!(!logically_equal(1.5, 1.5000000000000002));
        assert!(!logically_equal(f64::NAN, f64::INFINITY));
    }

    #[test]
    fn path_selection_is_explicit() {
        // Bulk copy: both layouts advance the last axis by one element, so a whole row of
        // four goes in one copy.
        for (dims, src, dst) in [
            (vec![3, 4], vec![4, 1], vec![8, 1]),  // padded rows
            (vec![3, 4], vec![4, 1], vec![-4, 1]), // reversed rows
            (vec![2, 3, 4], vec![12, 4, 1], vec![24, 4, 1]),
        ] {
            let remap = remap(dims.clone(), src.clone(), dst.clone(), bytes(1));
            assert_eq!(
                remap.run_len(&vec![0; dims.len()], remap.total),
                *dims.last().unwrap(),
                "{dims:?}: {src:?} → {dst:?} should copy whole runs"
            );
        }
        // Per element: the last axis is strided on at least one side.
        for (dims, src, dst) in [
            (vec![3, 4], vec![4, 1], vec![1, 3]),  // → column-major
            (vec![3, 4], vec![1, 3], vec![4, 1]),  // column-major →
            (vec![3, 4], vec![4, 1], vec![16, 4]), // strided last axis
        ] {
            let remap = remap(dims.clone(), src.clone(), dst.clone(), bytes(1));
            assert_eq!(
                remap.run_len(&vec![0; dims.len()], remap.total),
                1,
                "{dims:?}: {src:?} → {dst:?} should move single elements"
            );
        }
        // A rank-0 tensor is one element and has no run to copy.
        let scalar = remap(vec![], vec![], vec![], bytes(4));
        assert_eq!(scalar.run_len(&[], 1), 1);

        // A tiled target is contiguous *inside* a tile and jumps at its boundary, so the
        // run is the tile width — never the whole row, which would copy across the jump.
        let into_tiles = remap_into(vec![4, 4], &tiled(vec![2, 2], 0x01, 0x01), bytes(1));
        assert_eq!(into_tiles.run_len(&[0, 0], into_tiles.total), 2);
        assert_eq!(into_tiles.run_len(&[0, 1], into_tiles.total), 1); // one left in the tile
        assert_eq!(into_tiles.run_len(&[0, 2], into_tiles.total), 2); // the next tile

        // A column-major inner order has no run at all: consecutive elements of a row sit
        // a column apart inside the tile.
        let into_colmajor_tiles = remap_into(vec![4, 4], &tiled(vec![2, 2], 0x01, 0x02), bytes(1));
        assert_eq!(into_colmajor_tiles.run_len(&[0, 0], 4), 1);

        // Morton and Hilbert interleave, so neither ever runs.
        let into_morton = remap_into(
            vec![4, 4],
            &LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            bytes(1),
        );
        assert_eq!(into_morton.run_len(&[0, 0], 4), 1);
        let into_hilbert = remap_into(
            vec![4, 4],
            &LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap()),
            bytes(1),
        );
        assert_eq!(into_hilbert.run_len(&[0, 0], 4), 1);

        // Tiled against Hilbert, in both directions. The answer is one element either way,
        // and the *order* of the two questions is what keeps it cheap: Hilbert answers
        // without walking anything, so the tiled side is never asked to scan a tile row it
        // cannot batch. See `Addressing::scans`.
        let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(3, 2).unwrap());
        let tiles = tiled(vec![8, 8], 0x01, 0x01);
        let out = remap_between(vec![8, 8], &tiles, &hilbert, bytes(1));
        assert_eq!(out.run_len(&[0, 0], 64), 1);
        let back = remap_between(vec![8, 8], &hilbert, &tiles, bytes(1));
        assert_eq!(back.run_len(&[0, 0], 64), 1);

        // Two tables, walked together. The source's last axis runs in pairs (tile width 2,
        // table [0, 1, 4, 5, …]) and the destination's runs the whole row (one tile per
        // row, table [0, 1, 2, …]), so the answer alternates 2, 1, 2, 1 — and the walk
        // stops at the *shorter* run rather than scanning the destination's whole row for
        // every copy, which is what keeps the pair linear in the row.
        let narrow_tiles = remap_between(
            vec![4, 8],
            &tiled(vec![2, 2], 0x01, 0x01),
            &tiled(vec![1, 8], 0x01, 0x01),
            bytes(1),
        );
        assert_eq!(narrow_tiles.run_len(&[0, 0], 8), 2);
        assert_eq!(narrow_tiles.run_len(&[0, 1], 8), 1);
        assert_eq!(narrow_tiles.run_len(&[0, 2], 8), 2);
        // Reversed, the answer is the same: the walk is symmetric in its two sides.
        let reversed = remap_between(
            vec![4, 8],
            &tiled(vec![1, 8], 0x01, 0x01),
            &tiled(vec![2, 2], 0x01, 0x01),
            bytes(1),
        );
        assert_eq!(reversed.run_len(&[0, 0], 8), 2);
        assert_eq!(reversed.run_len(&[0, 1], 8), 1);

        // A Morton side never reaches the walk at all: its last-axis table has no unit
        // step (rank 2, bits [2, 2] gives [0, 2, 8, 10]), so the policy is `Single` and no
        // table is touched. This is why a Morton source feeding a tiled destination was
        // already linear, and why the pair above is the one that pins the joint walk.
        let morton_src = remap_between(
            vec![4, 4],
            &LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            &tiled(vec![1, 4], 0x01, 0x01),
            bytes(1),
        );
        assert_eq!(morton_src.runs, Runs::Single);
        assert_eq!(morton_src.run_len(&[0, 0], 4), 1);

        // The cast path: one element at a time whatever the two layouts would allow on
        // their own. Row-major into padded rows is the case that copies whole rows above,
        // and a conversion of the element type takes it off that path entirely.
        let casting = remap_casting(vec![3, 4], vec![4, 1], vec![8, 1]);
        assert_eq!(casting.runs, Runs::Single);
        assert_eq!(casting.run_len(&[0, 0], casting.total), 1);
    }

    /// A remap that also converts `float32` to `float16`: two element widths, and the
    /// fourth run path.
    fn remap_casting(dims: Vec<u64>, src: Vec<i64>, dst: Vec<i64>) -> Remap {
        let (src_width, dst_width) = (bytes(4), bytes(2));
        let cast = Cast::plan(ElementType::Float32, ElementType::Float16, src_width)
            .unwrap()
            .expect("float32 and float16 are different types");
        let shape = Shape::new(dims.clone()).unwrap();
        let source = source_geometry(
            &dims,
            Addressing::affine(&src, src_width.scale()).unwrap(),
            0,
            src_width,
            Some(affine_elements(&dims, &src)),
        )
        .unwrap();
        let destination = destination_geometry(
            &dims,
            Addressing::affine(&dst, dst_width.scale()).unwrap(),
            dst_width,
            Some(affine_elements(&dims, &dst)),
            None,
        )
        .unwrap();
        Remap::new(
            &shape,
            Some(src),
            Some(dst),
            Work::Cast(cast),
            source,
            destination,
        )
        .unwrap()
    }

    /// The geometry bound holds on both paths, at several element widths, with reversed and
    /// padded strides and a broadcast source.
    #[test]
    fn every_address_lies_inside_the_proved_geometry() {
        let cases: &[(Vec<u64>, Vec<i64>, Vec<i64>)] = &[
            (vec![3, 4], vec![4, 1], vec![1, 3]),
            (vec![3, 4], vec![4, 1], vec![8, 1]),
            (vec![3, 4], vec![-4, 1], vec![4, 1]),
            (vec![3, 4], vec![4, 1], vec![-4, 1]),
            (vec![3, 4], vec![0, 1], vec![4, 1]),
            (vec![3, 4], vec![4, 1], vec![0, 1]),
            (vec![2, 3, 4], vec![12, 4, 1], vec![1, 2, 6]),
            (vec![5], vec![1], vec![-1]),
        ];
        for (dims, src, dst) in cases {
            for scale in [1, 2, 4, 8, 16] {
                let remap = remap(dims.clone(), src.clone(), dst.clone(), bytes(scale));
                assert_addresses_stay_inside_their_geometry(&remap);
            }
        }
    }

    /// The same bound for the layouts with no stride vector, whose addresses come from a
    /// table or from the curve rather than from a dot product — including the padded cases,
    /// where the destination addresses less than it allocates.
    #[test]
    fn every_non_affine_address_lies_inside_the_proved_geometry() {
        let cases: &[(Vec<u64>, LayoutDescriptor)] = &[
            (vec![4, 4], tiled(vec![2, 2], 0x01, 0x01)),
            (vec![6, 8], tiled(vec![2, 4], 0x01, 0x01)),
            (vec![5, 5], tiled(vec![2, 2], 0x01, 0x02)), // boundary padding on both axes
            (vec![5, 5], tiled(vec![2, 2], 0x02, 0x01)),
            (vec![4, 4, 4], tiled(vec![2, 2, 2], 0x01, 0x01)),
            (
                vec![4, 4],
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            ),
            (
                vec![3, 3],
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()), // padded
            ),
            (
                vec![4, 4],
                LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap()),
            ),
            (
                vec![4, 4, 4],
                LayoutDescriptor::Hilbert(HilbertLayout::new(2, 3).unwrap()),
            ),
        ];
        for (dims, target) in cases {
            for scale in [1, 2, 4, 8] {
                let remap = remap_into(dims.clone(), target, bytes(scale));
                assert_addresses_stay_inside_their_geometry(&remap);
            }
        }
    }

    /// The claim `Remap::new` makes for a target with no stride vector: its addressing is
    /// injective, so the distinctness predicate is not needed. Checked exhaustively here,
    /// because the alternative is an unverified assertion in a comment.
    #[test]
    fn the_non_affine_targets_address_every_index_distinctly() {
        let cases: &[(Vec<u64>, LayoutDescriptor)] = &[
            (vec![4, 4], tiled(vec![2, 2], 0x01, 0x01)),
            (vec![5, 7], tiled(vec![2, 3], 0x01, 0x01)),
            (vec![5, 7], tiled(vec![2, 3], 0x02, 0x02)),
            (vec![5, 7], tiled(vec![3, 2], 0x01, 0x02)),
            (vec![5, 7], tiled(vec![1, 7], 0x01, 0x01)), // one tile per row
            (vec![6, 6], tiled(vec![6, 6], 0x01, 0x01)), // a single tile
            (vec![3, 4, 5], tiled(vec![2, 2, 2], 0x01, 0x01)),
            (
                vec![3, 3],
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            ),
            (
                vec![4, 7],
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 3]).unwrap()),
            ),
            (
                vec![3, 3, 3],
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2, 2]).unwrap()),
            ),
            (
                vec![2, 2],
                LayoutDescriptor::Hilbert(HilbertLayout::new(1, 2).unwrap()),
            ),
            (
                vec![8, 8],
                LayoutDescriptor::Hilbert(HilbertLayout::new(3, 2).unwrap()),
            ),
            (
                vec![4, 4, 4],
                LayoutDescriptor::Hilbert(HilbertLayout::new(2, 3).unwrap()),
            ),
        ];
        for (dims, target) in cases {
            let shape = Shape::new(dims.clone()).unwrap();
            let addressing = addressing_of(target, &shape, 1);
            let total: u64 = dims.iter().product();
            let mut seen = std::collections::HashMap::new();
            let mut idx = vec![0u64; dims.len()];
            for flat in 0..total {
                decode_into(flat, dims, &mut idx);
                let at = addressing.offset(&idx);
                if let Some(first) = seen.insert(at, idx.clone()) {
                    panic!(
                        "layout 0x{:02X} over {dims:?} maps {first:?} and {idx:?} both to {at}",
                        target.tag()
                    );
                }
            }
        }
    }

    /// A destination's extent is exactly what its own addresses need: one element past the
    /// highest, and no slack. An optimization that over-allocates would hide a bound error.
    #[test]
    fn a_destination_extent_is_tight() {
        let remap = remap(vec![3, 4], vec![4, 1], vec![1, 3], bytes(4));
        let mut idx = vec![0u64; 2];
        let mut highest = 0usize;
        for flat in 0..remap.total {
            decode_into(flat, &remap.out_dims, &mut idx);
            highest = highest.max(address_of(&remap.dst, &idx));
        }
        assert_eq!(
            highest + remap.src.width.scale() as usize,
            remap.dst.extent as usize
        );
    }

    /// A padded destination's extent is deliberately **not** tight: it holds whole tiles,
    /// including the boundary padding no index addresses. Allocating only what the indices
    /// reach would produce a buffer no conforming reader accepts.
    #[test]
    fn a_padded_destination_allocates_its_padding() {
        // Shape [5, 5] in 2×2 tiles: a 3×3 tile grid of 4 elements each, so 36 elements
        // hold a tensor of 25. The highest index [4, 4] sits in the last tile's first slot.
        let remap = remap_into(vec![5, 5], &tiled(vec![2, 2], 0x01, 0x01), bytes(1));
        assert_eq!(remap.dst.extent, 36);
        assert_eq!(remap.dst.addressed_end, 33);
        assert!(remap.dst.addressed_end < remap.dst.extent);
    }
}
