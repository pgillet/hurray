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
//! # The arithmetic contract
//!
//! Every address this module computes is **proved representable at planning time**, so the
//! run loop can use plain `int64` arithmetic without a per-element check. [`Geometry`] is
//! where that proof is established: it computes the per-axis byte contributions and the
//! lowest and highest byte a layout addresses in checked `int128`, and refuses the
//! conversion unless all of them fit in `int64` *and* inside the largest slice this host
//! can address. The
//! argument the loop then relies on is recorded on [`Remap::byte_address`].
//!
//! # Maintenance: the proof is a standing obligation, not a one-time check
//!
//! The arithmetic above is sound only while every address the engine computes comes from
//! the same validated [`Geometry`]. An optimization that adds a faster path — a wider bulk
//! copy, a per-axis specialisation, a precomputed row table — inherits that obligation, and
//! the cost of breaking it is an out-of-bounds write through the raw pointer in
//! `parallel.rs`. Three rules keep it:
//!
//! 1. **Every address comes from [`Remap::byte_address`].** No open-coded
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
//! There are two paths today — per element, and one copy per contiguous run — three
//! addressing forms, and two destinations, the safe slice and the shared raw pointer. A
//! third of any of them is where to re-read this list.

use std::ops::Range;

use hurray_core::layout::addressing::HilbertCoder;
use hurray_core::{strides_provably_distinct, Distinctness, ElementType, Shape};

use crate::dest::DestinationBytes;
use crate::{Error, Result, RunReport};

/// Bytes of output a single work item aims to cover.
///
/// Large enough that the per-item setup (an index decode and a stride dot product) is
/// noise against the copying, small enough that a few-megabyte tensor still has items
/// left to steal on a many-core fan-out. Not a knob: a work item is an implementation
/// detail of the partition, and a caller that wants different granularity wants
/// `run_range` (ADR-044 § 6).
const TARGET_ITEM_BYTES: u64 = 256 * 1024;

/// The largest byte count that can be presented to a run as `&mut [u8]`.
///
/// Rust caps a slice at `isize::MAX` bytes, so a destination beyond this cannot be handed
/// over at all, whatever the caller allocates it from — which makes it a planning-time
/// refusal rather than a run-time surprise. It is also what keeps every address in
/// [`Geometry`] convertible to `usize` without a narrowing check in the loop.
const ADDRESSABLE_LIMIT: i128 = isize::MAX as i128;

/// How a layout turns a logical index into a byte offset from its base.
///
/// Three forms cover every dense layout the format defines, and the split is by what the
/// address *needs*, not by layout tag:
///
/// | Form | Address | Layouts |
/// |---|---|---|
/// | [`Addressing::Affine`] | `Σ idx[k] × byte_stride[k]` | row-major, column-major, strided |
/// | [`Addressing::Separable`] | `Σ byte_table[k][idx[k]]` | tiled, Morton |
/// | [`Addressing::Hilbert`] | one transform over the whole index | Hilbert |
///
/// `Affine` is a special case of `Separable` and is kept apart anyway: a stride costs no
/// memory per index, and an axis can be millions of elements long.
#[derive(Debug, Clone)]
pub(crate) enum Addressing {
    /// Per-axis strides in **bytes**: `stride[k] × elem_bytes`.
    Affine { byte_strides: Vec<i64> },
    /// Per-axis contributions in **bytes**, one entry per logical index on that axis, from
    /// `hurray_core::layout::LayoutDescriptor::separable_axis_offsets`.
    Separable { byte_tables: Vec<Vec<i64>> },
    /// Skilling's transform, which mixes the coordinates and so has no per-axis form.
    Hilbert {
        coder: HilbertCoder,
        elem_bytes: i64,
    },
}

impl Addressing {
    /// The affine form, from a layout's element strides.
    pub(crate) fn affine(strides: &[i64], elem_bytes: u64) -> Result<Self> {
        let eb = i128::from(elem_bytes);
        let byte_strides = strides
            .iter()
            .map(|&stride| {
                fits_i64(
                    i128::from(stride)
                        .checked_mul(eb)
                        .ok_or(hurray_core::Error::AddressOverflow)?,
                )
            })
            .collect::<Result<Vec<i64>>>()?;
        Ok(Self::Affine { byte_strides })
    }

    /// The separable form, from a layout's per-axis element-offset tables.
    pub(crate) fn separable(tables: Vec<Vec<i64>>, elem_bytes: u64) -> Result<Self> {
        let eb = i128::from(elem_bytes);
        let byte_tables = tables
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
        Ok(Self::Separable { byte_tables })
    }

    /// The Hilbert form, which computes an offset from the whole index at once.
    pub(crate) fn hilbert(coder: HilbertCoder, elem_bytes: u64) -> Result<Self> {
        Ok(Self::Hilbert {
            coder,
            elem_bytes: fits_i64(i128::from(elem_bytes))?,
        })
    }

    /// The byte offset of `idx` from the layout's base.
    ///
    /// Overflow is impossible for an index of the shape this addressing was built for:
    /// see [`Remap::byte_address`], which states the proof and is the only caller.
    #[inline]
    fn offset(&self, idx: &[u64]) -> i64 {
        match self {
            Self::Affine { byte_strides } => idx
                .iter()
                .zip(byte_strides.iter())
                .fold(0i64, |acc, (&i, &byte_stride)| acc + i as i64 * byte_stride),
            Self::Separable { byte_tables } => {
                idx.iter()
                    .zip(byte_tables.iter())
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
            Self::Hilbert { coder, elem_bytes } => coder.element_offset(idx) as i64 * elem_bytes,
        }
    }

    /// The extreme low and high byte offsets this addressing reaches over `dims`, each
    /// clamped past zero, in checked `int128`.
    ///
    /// Clamping is what makes the pair bound every **partial** sum and not just the total:
    /// `low` only ever accumulates terms at most 0 and `high` terms at least 0, so
    /// dropping any subset of axes from a sum keeps it inside `[low, high]`. That is the
    /// property [`Remap::byte_address`]'s proof rests on.
    fn extremes(&self, dims: &[u64], elem_bytes: u64) -> Result<(i128, i128)> {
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
            Self::Affine { byte_strides } => {
                for (&byte_stride, &dim) in byte_strides.iter().zip(dims.iter()) {
                    // The extreme index on an axis is the only one that can be extreme in
                    // the offset, because the contribution is linear in the index.
                    let extent = i128::from(dim - 1);
                    add(i128::from(byte_stride)
                        .checked_mul(extent)
                        .ok_or(hurray_core::Error::AddressOverflow)?)?;
                }
            }
            Self::Separable { byte_tables } => {
                for table in byte_tables {
                    // A table's contribution is not monotone in the index — a tiled axis
                    // steps back to the tile's start at every boundary — so both ends come
                    // from a scan rather than from the last index.
                    add(i128::from(table.iter().copied().min().unwrap_or(0)))?;
                    add(i128::from(table.iter().copied().max().unwrap_or(0)))?;
                }
            }
            Self::Hilbert {
                coder,
                elem_bytes: _,
            } => {
                // The curve is a bijection onto its padded cube and every dimension fills
                // it (`hilbert.md § Validity Constraints`), so the offsets are exactly
                // `0 ..= 2^(rank × order) - 1` and no scan is needed.
                let cells = i128::from(coder.buffer_elements()?);
                add((cells - 1)
                    .checked_mul(i128::from(elem_bytes))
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
    fn unit_run(&self, axis: usize, start: u64, limit: u64, elem_bytes: i64) -> u64 {
        match self {
            Self::Affine { byte_strides } => {
                if byte_strides.get(axis) == Some(&elem_bytes) {
                    limit
                } else {
                    1
                }
            }
            Self::Separable { byte_tables } => {
                let table = &byte_tables[axis];
                let start = start as usize;
                let mut n = 1u64;
                // A tiled axis is contiguous *within* a tile and jumps at its boundary, so
                // the run is found by walking rather than by a stride comparison.
                while n < limit
                    && table[start + n as usize] - table[start + n as usize - 1] == elem_bytes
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

    /// Whether two addressings place every index of `dims` at the same byte offset.
    ///
    /// Sufficient, not necessary: two separable forms could differ by constants that
    /// cancel across axes and still agree everywhere. A missed equality costs a copy that
    /// reproduces the source exactly, never a wrong answer, and the case that matters —
    /// a target spelling the source's own layout — is caught.
    pub(crate) fn addresses_identically(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Affine { byte_strides: a }, Self::Affine { byte_strides: b }) => a == b,
            (Self::Separable { byte_tables: a }, Self::Separable { byte_tables: b }) => a == b,
            (
                Self::Hilbert {
                    coder: a,
                    elem_bytes: ae,
                },
                Self::Hilbert {
                    coder: b,
                    elem_bytes: be,
                },
            ) => a == b && ae == be,
            _ => false,
        }
    }
}

/// The validated byte geometry of one tensor: where its elements live, relative to the
/// start of its buffer.
///
/// Constructing one is the proof obligation; using one is arithmetic that cannot fail.
#[derive(Debug, Clone)]
pub(crate) struct Geometry {
    /// Byte address of logical element `[0, …, 0]`, from the start of the buffer. Equal to
    /// the descriptor's `byte_offset` for a source, and chosen by the plan for a
    /// destination — non-zero exactly when a stride is negative.
    base: i64,
    /// How this layout turns an index into an offset from `base`.
    addressing: Addressing,
    /// One past the highest byte **any index addresses**. The bound the run loop's
    /// arithmetic is proved against; never above `extent`.
    addressed_end: u64,
    /// One past the last byte of the smallest buffer that can hold this tensor — the
    /// layout's own buffer size. Above `addressed_end` for a padded layout, whose
    /// boundary tiles or unused curve cells are storage no index reaches
    /// (`tiled.md § Boundary Padding`, `morton.md § Buffer Size`). Zero for an empty
    /// tensor, which addresses nothing.
    extent: u64,
    /// The lowest byte the layout addresses, from the start of the buffer. Never negative:
    /// that is checked at construction.
    lowest: u64,
}

impl Geometry {
    /// The byte address of logical element `[0, …, 0]`, which is a descriptor's
    /// `byte_offset`.
    pub(crate) fn byte_offset(&self) -> u64 {
        // Non-negative by construction (checked in `geometry`).
        self.base as u64
    }

    /// One past the last byte of the smallest buffer that can hold this tensor, padding
    /// included.
    pub(crate) fn extent(&self) -> u64 {
        self.extent
    }

    /// The addressing this geometry walks.
    pub(crate) fn addressing(&self) -> &Addressing {
        &self.addressing
    }
}

/// The geometry of a tensor whose base address is already fixed — a source, whose
/// `byte_offset` its descriptor declares.
pub(crate) fn source_geometry(
    dims: &[u64],
    addressing: Addressing,
    byte_offset: u64,
    elem_bytes: u64,
    buffer_elements: Option<u64>,
) -> Result<Geometry> {
    geometry(
        dims,
        addressing,
        i128::from(byte_offset),
        elem_bytes,
        buffer_elements,
    )
}

/// The geometry of a tensor this plan is placing — a destination, whose base is derived
/// rather than declared.
///
/// The base is the layout's own negative reach: a negative stride reverses an axis, so
/// element `[0, …, 0]` is not the lowest address the tensor touches, and the plan must put
/// it that far into the buffer. For non-negative strides the base is 0.
pub(crate) fn destination_geometry(
    dims: &[u64],
    addressing: Addressing,
    elem_bytes: u64,
    buffer_elements: Option<u64>,
) -> Result<Geometry> {
    // Measured from a base of 0 first, purely to learn how far below it the layout reaches.
    let reach = if dims.contains(&0) {
        0
    } else {
        addressing.extremes(dims, elem_bytes)?.0
    };
    geometry(dims, addressing, -reach, elem_bytes, buffer_elements)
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
    elem_bytes: u64,
    buffer_elements: Option<u64>,
) -> Result<Geometry> {
    let eb = i128::from(elem_bytes);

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
        });
    }

    // Every index along an axis is cast to `int64` in the address loop, so the largest of
    // them has to fit. Checking it outright is what lets `byte_address` state its proof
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

    let (low_sum, high_sum) = addressing.extremes(dims, elem_bytes)?;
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
        // every element is addressable. For a destination it cannot happen, because the
        // base is derived from the reach.
        return Err(Error::LayoutReachesBelowBuffer {
            byte_offset: u64::try_from(base).unwrap_or(u64::MAX),
            below: lowest,
        });
    }
    // The buffer runs from the lowest byte addressed to that point plus the layout's own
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
            what: "the byte extent of a tensor's layout",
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
fn joint_unit_run(a: &[i64], b: &[i64], start: u64, limit: u64, elem_bytes: i64) -> u64 {
    let start = start as usize;
    let mut n = 1u64;
    while n < limit {
        let i = start + n as usize;
        if a[i] - a[i - 1] != elem_bytes || b[i] - b[i - 1] != elem_bytes {
            break;
        }
        n += 1;
    }
    n
}

/// Which run policy a pair of geometries admits (see [`Runs`]).
fn run_policy(src: &Geometry, dst: &Geometry, rank: usize, elem_bytes: u64) -> Runs {
    // A rank-0 tensor is a single element: there is no row to copy.
    if rank == 0 {
        return Runs::Single;
    }
    let last = rank - 1;
    let eb = elem_bytes as i64;
    // A side that can never advance the last axis one element at a time settles it for
    // both: a copy spans two elements only if *both* layouts step through them.
    let batches = |addressing: &Addressing| match addressing {
        Addressing::Affine { byte_strides } => byte_strides.get(last) == Some(&eb),
        Addressing::Separable { byte_tables } => byte_tables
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
    /// The byte offset of `idx` from the layout's base.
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
            .fold(0i64, |acc, (&i, &byte_stride)| acc + i as i64 * byte_stride)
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
    /// The byte addressing lives in the two geometries; these are kept because two
    /// questions are about the strides themselves rather than about an address: which
    /// axes the target broadcasts, and whether the target is *proved* to address every
    /// element distinctly. Both are affine-only — a zero stride is the only broadcast
    /// mechanism the format has, and the other dense layouts are injective by
    /// construction.
    src_strides: Option<Vec<i64>>,
    dst_strides: Option<Vec<i64>>,
    src: Geometry,
    dst: Geometry,
    /// Bytes per element. Sub-byte types are refused at plan time, so this is exact — and
    /// the disjointness argument on [`Remap::byte_address`] depends on it being exact.
    elem_bytes: u64,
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
        elem_bytes: u64,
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
        // The two refusals are kept apart because they have different remedies: an
        // aliasing target is refused forever, an unproved one only until the proof is
        // stronger. `Distinctness` is exhaustive, so a new verdict would break this match
        // rather than fall silently into the accepting arm.
        let verdict = match &dst_strides {
            Some(strides) => strides_provably_distinct(strides, &out_dims)?,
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
                    strides: dst_strides.unwrap_or_default(),
                    dims: out_dims,
                })
            }
            Distinctness::NotProven => {
                return Err(Error::TargetNotProvablyDistinct {
                    strides: dst_strides.unwrap_or_default(),
                    dims: out_dims,
                })
            }
        }

        // An empty tensor has an empty cover: `total` is 0 and no item is generated.
        let total = if dims.contains(&0) {
            0
        } else {
            out_dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or(hurray_core::Error::AddressOverflow)?
        };
        let item_elements = (TARGET_ITEM_BYTES / elem_bytes.max(1)).max(1);
        let items = total.div_ceil(item_elements);
        let item_count = usize::try_from(items).map_err(|_| Error::BeyondHostLimit {
            what: "the work-item count",
            value: i128::from(items),
            limit: usize::MAX as i128,
        })?;
        let runs = run_policy(&src, &dst, out_dims.len(), elem_bytes);
        Ok(Self {
            dims,
            out_dims,
            src_strides,
            dst_strides,
            src,
            dst,
            elem_bytes,
            total,
            item_elements,
            item_count,
            runs,
        })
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
    /// an affine source with a zero stride on the same axis already holds one value there,
    /// so there is nothing to establish. Every other source addresses each index
    /// distinctly, so only the data can say whether the values repeat, and the axis must
    /// go to the survey.
    ///
    /// Reading this off `src_strides.is_some()` instead was a silent value loss: a tiled
    /// `[[1, 2], [3, 4]]` into a target with strides `[0, 1]` planned as `Ready` and
    /// produced `[[1, 2]]`, discarding 3 and 4.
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
                // holds a single value along it by construction.
                Some(src) => src[k] != 0,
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
        let eb = self.elem_bytes as i64;
        let (src, dst) = (self.src.addressing(), self.dst.addressing());
        // Two tables: walk them together, so neither side's scan outruns the answer.
        if let (
            Addressing::Separable {
                byte_tables: source,
            },
            Addressing::Separable {
                byte_tables: target,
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

    /// Runs work items `items`, copying elements from `src` into `dst`.
    ///
    /// The addressing forms are matched **here**, once, and the loop that follows is
    /// monomorphic in them (see [`Walk`]).
    pub(crate) fn run_items<D: DestinationBytes>(
        &self,
        src: &[u8],
        dst: &mut D,
        items: Range<usize>,
    ) -> RunReport {
        match (self.src.addressing(), self.dst.addressing()) {
            (
                Addressing::Affine {
                    byte_strides: source,
                },
                Addressing::Affine {
                    byte_strides: target,
                },
            ) => self.copy_items(src, dst, items, AffineWalk(source), AffineWalk(target)),
            (source, target) => self.copy_items(src, dst, items, AnyWalk(source), AnyWalk(target)),
        }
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
        let start = (items.start as u64)
            .saturating_mul(self.item_elements)
            .min(self.total);
        let end = (items.end as u64)
            .saturating_mul(self.item_elements)
            .min(self.total);
        if start >= end {
            return RunReport::default();
        }
        let eb = self.elem_bytes as usize;
        let mut idx = vec![0u64; self.out_dims.len()];
        self.decode(start, &mut idx);
        let mut remaining = end - start;
        let mut elements = 0u64;
        while remaining > 0 {
            // A run of `n` elements that is contiguous in both layouts is one copy.
            let n = self.run_len(&idx, remaining);
            let src_at = self.byte_address_with(&src_walk, &self.src, &idx);
            let dst_at = self.byte_address_with(&dst_walk, &self.dst, &idx);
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
        RunReport::new(elements, elements.saturating_mul(self.elem_bytes))
    }

    /// Establishes that the data repeats along every collapsed axis, which is what makes
    /// collapsing one value-preserving (ADR-044 § 14b).
    ///
    /// Reads the whole source: the claim is about every element, and a sampled check
    /// would make the conversion's exactness a probability.
    pub(crate) fn verify_repetition(&self, src: &[u8]) -> Result<()> {
        let collapsed = self.collapsed_axes();
        if collapsed.is_empty() {
            return Ok(());
        }
        let eb = self.elem_bytes as usize;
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
            let a = self.byte_address(&self.src, &idx);
            let b = self.byte_address(&self.src, &kept);
            if src[a..a + eb] != src[b..b + eb] {
                return Err(Error::RepetitionNotHeld {
                    dim,
                    index: idx.clone(),
                });
            }
        }
        Ok(())
    }

    /// The byte address of logical index `idx` in one of the two tensors.
    ///
    /// # Why plain `int64` arithmetic cannot overflow here
    ///
    /// [`Addressing::offset`] sums one term `t_k` per axis — a stride product, a table
    /// entry, or, for Hilbert, a single term for the whole index. Each `t_k` lies in the
    /// range [`Addressing::extremes`] reported for that axis, and `extremes` accumulated
    /// those ranges into `low` and `high` **clamped past zero**: `low` holds only terms at
    /// most `0`, `high` only terms at least `0`. [`geometry`] then refused the conversion
    /// unless `base + low` and `base + high + elem_bytes` both fit in `[0, isize::MAX]`.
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
    fn byte_address(&self, geometry: &Geometry, idx: &[u64]) -> usize {
        self.byte_address_with(&AnyWalk(geometry.addressing()), geometry, idx)
    }

    /// [`Remap::byte_address`] with the addressing form already chosen. **The** place a
    /// byte address is formed: the proof above is stated for this arithmetic, and a copy
    /// of it elsewhere would not be covered by it (maintenance rule 1).
    #[inline]
    fn byte_address_with<W: Walk>(&self, walk: &W, geometry: &Geometry, idx: &[u64]) -> usize {
        let address = geometry.base + walk.offset(idx);
        debug_assert!(
            address >= geometry.lowest as i64 && (address as u64) < geometry.addressed_end,
            "address {address} outside the proved range [{}, {})",
            geometry.lowest,
            geometry.addressed_end
        );
        address as usize
    }

    #[inline]
    fn decode(&self, flat: u64, idx: &mut [u64]) {
        decode_into(flat, &self.out_dims, idx);
    }

    #[inline]
    fn advance(&self, idx: &mut [u64], by: u64) {
        if idx.is_empty() {
            return;
        }
        let mut k = idx.len() - 1;
        idx[k] += by;
        while idx[k] >= self.out_dims[k] {
            idx[k] = 0;
            if k == 0 {
                return;
            }
            k -= 1;
            idx[k] += 1;
        }
    }
}

/// Decodes a flat row-major position into a multi-dimensional index over `dims`.
#[inline]
fn decode_into(mut flat: u64, dims: &[u64], idx: &mut [u64]) {
    for k in (0..dims.len()).rev() {
        idx[k] = flat % dims[k];
        flat /= dims[k];
    }
}

/// Bytes per element, or an error for a type this crate cannot move yet.
///
/// Sub-byte types (`int4`, `bool`, the `float6` pair) are packed, so moving one element
/// is a bit-field edit rather than a copy, and a negative stride can land a tensor's base
/// part-way through a byte. Both are real conversions and both are their own pass; a
/// refusal here is better than a silently wrong byte.
///
/// Whole-byte elements are also what makes the disjointness argument of § 6 hold: two
/// distinct element offsets are `elem_bytes` apart or more, so their byte ranges cannot
/// overlap. A packed type would break that, which is a second reason the refusal is not
/// merely about convenience.
pub(crate) fn element_bytes(
    ty: ElementType,
    ext: Option<&hurray_core::ExtensionTypeDescriptor>,
) -> Result<u64> {
    let bits = match (ty.bit_width(), ext) {
        // An extension type declares `bit_width = 0` as a sentinel; its own descriptor
        // carries the real width, which is enough to *move* a value even though it is
        // not enough to interpret one (ADR-044 § 14g).
        (0, Some(e)) => {
            if e.packing_factor != 1 {
                return Err(Error::unsupported_element_type(
                    ty,
                    "a packed extension type needs the sub-byte packing pass",
                ));
            }
            e.bit_width
        }
        (0, None) => {
            return Err(Error::unsupported_element_type(
                ty,
                "the element width is unknown without an extension type descriptor",
            ))
        }
        (bits, _) => bits,
    };
    if bits == 0 || bits % 8 != 0 {
        return Err(Error::unsupported_element_type(
            ty,
            "sub-byte element types need the packing pass: moving one element is a \
             bit-field edit, not a copy",
        ));
    }
    Ok(u64::from(bits) / 8)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use hurray_core::layout::{
        HilbertLayout, LayoutDescriptor, MortonLayout, StridedLayout, TiledLayout,
    };

    use super::*;

    /// The buffer size of an affine layout, through core's own rule.
    fn affine_elements(dims: &[u64], strides: &[i64]) -> u64 {
        let shape = Shape::new(dims.to_vec()).unwrap();
        LayoutDescriptor::Strided(StridedLayout::new(strides.to_vec()))
            .buffer_element_count(&shape)
            .unwrap()
            .unwrap()
    }

    fn remap(dims: Vec<u64>, src: Vec<i64>, dst: Vec<i64>, elem_bytes: u64) -> Remap {
        let shape = Shape::new(dims.clone()).unwrap();
        let src_addressing = Addressing::affine(&src, elem_bytes).unwrap();
        let dst_addressing = Addressing::affine(&dst, elem_bytes).unwrap();
        // A source with a negative stride needs its base placed above its own reach, which
        // is what a real descriptor's `byte_offset` does.
        let reach = if dims.contains(&0) {
            0
        } else {
            src_addressing.extremes(&dims, elem_bytes).unwrap().0
        };
        let byte_offset = u64::try_from(-reach).unwrap();
        let source = source_geometry(
            &dims,
            src_addressing,
            byte_offset,
            elem_bytes,
            Some(affine_elements(&dims, &src)),
        )
        .unwrap();
        let destination = destination_geometry(
            &dims,
            dst_addressing,
            elem_bytes,
            Some(affine_elements(&dims, &dst)),
        )
        .unwrap();
        Remap::new(
            &shape,
            Some(src),
            Some(dst),
            elem_bytes,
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
        elem_bytes: u64,
    ) -> Remap {
        let shape = Shape::new(dims.clone()).unwrap();
        let elements = |layout: &LayoutDescriptor| layout.buffer_element_count(&shape).unwrap();
        let src_geometry = source_geometry(
            &dims,
            addressing_of(source, &shape, elem_bytes),
            0,
            elem_bytes,
            elements(source),
        )
        .unwrap();
        let dst_geometry = destination_geometry(
            &dims,
            addressing_of(target, &shape, elem_bytes),
            elem_bytes,
            elements(target),
        )
        .unwrap();
        Remap::new(
            &shape,
            source.dense_element_strides(&shape).unwrap(),
            target.dense_element_strides(&shape).unwrap(),
            elem_bytes,
            src_geometry,
            dst_geometry,
        )
        .unwrap()
    }

    /// A remap whose destination is a layout with no stride vector.
    fn remap_into(dims: Vec<u64>, target: &LayoutDescriptor, elem_bytes: u64) -> Remap {
        let shape = Shape::new(dims.clone()).unwrap();
        let src: Vec<i64> = LayoutDescriptor::RowMajor
            .dense_element_strides(&shape)
            .unwrap()
            .unwrap();
        let dst_addressing = addressing_of(target, &shape, elem_bytes);
        let source = source_geometry(
            &dims,
            Addressing::affine(&src, elem_bytes).unwrap(),
            0,
            elem_bytes,
            Some(affine_elements(&dims, &src)),
        )
        .unwrap();
        let destination = destination_geometry(
            &dims,
            dst_addressing,
            elem_bytes,
            Some(target.buffer_element_count(&shape).unwrap().unwrap()),
        )
        .unwrap();
        Remap::new(&shape, Some(src), None, elem_bytes, source, destination).unwrap()
    }

    /// The addressing of any dense layout, by the same capability order `plan` uses.
    fn addressing_of(layout: &LayoutDescriptor, shape: &Shape, elem_bytes: u64) -> Addressing {
        if let Some(strides) = layout.dense_element_strides(shape).unwrap() {
            Addressing::affine(&strides, elem_bytes).unwrap()
        } else if let Some(tables) = layout.separable_axis_offsets(shape).unwrap() {
            Addressing::separable(tables, elem_bytes).unwrap()
        } else if let LayoutDescriptor::Hilbert(h) = layout {
            Addressing::hilbert(HilbertCoder::new(h, shape).unwrap(), elem_bytes).unwrap()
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
        let elem = remap.elem_bytes as usize;
        for flat in 0..remap.total {
            decode_into(flat, &remap.out_dims, &mut idx);
            for (name, geometry) in [("source", &remap.src), ("destination", &remap.dst)] {
                let at = remap.byte_address(geometry, &idx);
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
    #[test]
    fn path_selection_is_explicit() {
        // Bulk copy: both layouts advance the last axis by one element, so a whole row of
        // four goes in one copy.
        for (dims, src, dst) in [
            (vec![3, 4], vec![4, 1], vec![8, 1]),  // padded rows
            (vec![3, 4], vec![4, 1], vec![-4, 1]), // reversed rows
            (vec![2, 3, 4], vec![12, 4, 1], vec![24, 4, 1]),
        ] {
            let remap = remap(dims.clone(), src.clone(), dst.clone(), 1);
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
            let remap = remap(dims.clone(), src.clone(), dst.clone(), 1);
            assert_eq!(
                remap.run_len(&vec![0; dims.len()], remap.total),
                1,
                "{dims:?}: {src:?} → {dst:?} should move single elements"
            );
        }
        // A rank-0 tensor is one element and has no run to copy.
        let scalar = remap(vec![], vec![], vec![], 4);
        assert_eq!(scalar.run_len(&[], 1), 1);

        // A tiled target is contiguous *inside* a tile and jumps at its boundary, so the
        // run is the tile width — never the whole row, which would copy across the jump.
        let into_tiles = remap_into(vec![4, 4], &tiled(vec![2, 2], 0x01, 0x01), 1);
        assert_eq!(into_tiles.run_len(&[0, 0], into_tiles.total), 2);
        assert_eq!(into_tiles.run_len(&[0, 1], into_tiles.total), 1); // one left in the tile
        assert_eq!(into_tiles.run_len(&[0, 2], into_tiles.total), 2); // the next tile

        // A column-major inner order has no run at all: consecutive elements of a row sit
        // a column apart inside the tile.
        let into_colmajor_tiles = remap_into(vec![4, 4], &tiled(vec![2, 2], 0x01, 0x02), 1);
        assert_eq!(into_colmajor_tiles.run_len(&[0, 0], 4), 1);

        // Morton and Hilbert interleave, so neither ever runs.
        let into_morton = remap_into(
            vec![4, 4],
            &LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            1,
        );
        assert_eq!(into_morton.run_len(&[0, 0], 4), 1);
        let into_hilbert = remap_into(
            vec![4, 4],
            &LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap()),
            1,
        );
        assert_eq!(into_hilbert.run_len(&[0, 0], 4), 1);

        // Tiled against Hilbert, in both directions. The answer is one element either way,
        // and the *order* of the two questions is what keeps it cheap: Hilbert answers
        // without walking anything, so the tiled side is never asked to scan a tile row it
        // cannot batch. See `Addressing::scans`.
        let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(3, 2).unwrap());
        let tiles = tiled(vec![8, 8], 0x01, 0x01);
        let out = remap_between(vec![8, 8], &tiles, &hilbert, 1);
        assert_eq!(out.run_len(&[0, 0], 64), 1);
        let back = remap_between(vec![8, 8], &hilbert, &tiles, 1);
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
            1,
        );
        assert_eq!(narrow_tiles.run_len(&[0, 0], 8), 2);
        assert_eq!(narrow_tiles.run_len(&[0, 1], 8), 1);
        assert_eq!(narrow_tiles.run_len(&[0, 2], 8), 2);
        // Reversed, the answer is the same: the walk is symmetric in its two sides.
        let reversed = remap_between(
            vec![4, 8],
            &tiled(vec![1, 8], 0x01, 0x01),
            &tiled(vec![2, 2], 0x01, 0x01),
            1,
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
            1,
        );
        assert_eq!(morton_src.runs, Runs::Single);
        assert_eq!(morton_src.run_len(&[0, 0], 4), 1);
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
            for elem_bytes in [1, 2, 4, 8, 16] {
                let remap = remap(dims.clone(), src.clone(), dst.clone(), elem_bytes);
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
            for elem_bytes in [1, 2, 4, 8] {
                let remap = remap_into(dims.clone(), target, elem_bytes);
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
        let remap = remap(vec![3, 4], vec![4, 1], vec![1, 3], 4);
        let mut idx = vec![0u64; 2];
        let mut highest = 0usize;
        for flat in 0..remap.total {
            decode_into(flat, &remap.out_dims, &mut idx);
            highest = highest.max(remap.byte_address(&remap.dst, &idx));
        }
        assert_eq!(
            highest + remap.elem_bytes as usize,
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
        let remap = remap_into(vec![5, 5], &tiled(vec![2, 2], 0x01, 0x01), 1);
        assert_eq!(remap.dst.extent, 36);
        assert_eq!(remap.dst.addressed_end, 33);
        assert!(remap.dst.addressed_end < remap.dst.extent);
    }
}
