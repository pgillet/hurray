//! Materialising a sparse tensor: stored entries scattered into a dense layout.
//!
//! The dense engine in [`crate::remap`] is one loop over the output index space, reading
//! at the source's addressing and writing at the target's. A sparse source does not fit
//! that shape, and the reason is worth stating precisely: its layout is not a function
//! from index to address at all. It is an *enumeration* of stored entries, each carrying
//! the index it belongs to — so asking it for the element at a logical index means a
//! search, and walking the output cover would turn a conversion into `nnz log nnz`
//! lookups per element.
//!
//! The traversal is therefore inverted, and it has two halves:
//!
//! 1. **The fill.** Every coordinate the source does not store denotes zero
//!    (`memory-layout.md` § Stored Entries and `nnz`), so the dense output is zero
//!    everywhere the entries do not reach. Written first, over the output cover.
//! 2. **The scatter.** Each stored entry is read in storage order and written at the
//!    address its coordinate has in the target layout, overwriting the zero the fill put
//!    there.
//!
//! The order is load-bearing and cannot be reversed: the fill does not know which
//! addresses the scatter will write, so zeroing afterwards would erase values.
//!
//! # What makes the zero one byte pattern, and the two types it is not one for
//!
//! The fill writes zero **bytes** rather than an encoded element, which holds for *most*
//! of the format's element types and not for all of them: an integer's `0`, `false`, an
//! IEEE-style `+0.0` at every width the format defines, and a complex `(+0.0, +0.0)` are
//! each all-zero bits, and a packed element is then a zero bit field that whole zero bytes
//! also give.
//!
//! Two types are excluded, and [`zero_is_known`] is where the question is answered once:
//! an **extension** type, whose values this crate cannot interpret, and `float8_e8m0`,
//! which has **no zero at all** — it is an exponent-only scale type, and the `0x00` a fill
//! would write is a reserved pattern `element-types.md § Float8 Variants` forbids as a data
//! value. Both are refused in [`Scatter::plan`]; neither restricts moving such a tensor
//! between dense layouts, which writes no value its source did not hold.
//!
//! # The address proof, and why it is not the dense one
//!
//! [`crate::remap::address_of`] is sound for an index of the shape its [`Geometry`] was
//! built for, and the dense engine satisfies that by construction: it generates indices
//! by walking the cover. Here an index comes from the **data** — a coordinate read out of
//! an index buffer — so the proof needs one more step, and it is the one this module
//! never skips: *every coordinate is bounds-checked against the shape before it is used
//! to form an address*. A conversion whose source claims a coordinate outside its own
//! shape is refused, never clamped, and never addressed.
//!
//! That check is also what keeps the plan-reuse boundary (ADR-044 § 4) safe. A sparse
//! plan reads no bytes at plan time, so the index structures it will walk are not part of
//! what the descriptors promised; mutating them between plans cannot produce a write
//! outside the destination, because the check is in the run and not in the plan.

use hurray_core::{descriptor::TensorDescriptor, DeviceTag, ElementType, LayoutDescriptor};

use crate::cast::{Cast, Gate, Refused};
use crate::dest::DestinationBytes;
use crate::error::{Error, Result};
use crate::packed;
use crate::plan::RunReport;
use crate::remap::{address_of, advance_index, source_geometry, Addressing, Geometry, Work};
use crate::width::ElementWidth;

/// Bytes per `uint64` entry of a sparse index buffer — the element type every sparse
/// layout's index structures use, whatever the tensor's own.
const INDEX_BYTES: u64 = 8;

/// How a sparse layout enumerates its stored entries, and where it keeps the coordinates.
///
/// Three arms for four layouts: CSR and CSC differ only in which axis they compress and
/// which they store per entry, so they share one enumerator rather than two that would
/// drift apart (`csr.md`, `csc.md`).
#[derive(Debug, Clone)]
pub(crate) enum IndexStructure {
    /// COO: buffer 1 holds one `rank`-tuple per entry, row-major (`coo.md`).
    Coo {
        /// Whether the descriptor claims lexicographic order, which is then verified:
        /// a claim a reader may act on (`coo.md` § Storage Order permits a binary search
        /// on it) is a claim this crate checks rather than trusts.
        is_sorted: bool,
    },
    /// CSR and CSC: buffer 2 is a pointer array over `compressed` and buffer 1 holds one
    /// coordinate on `stored` per entry.
    Compressed {
        /// The axis whose slices the pointer array delimits — rows for CSR, columns for
        /// CSC.
        compressed: usize,
        /// The axis whose coordinate each entry carries.
        stored: usize,
    },
    /// CSF: a tree of `rank` levels, `(pos_L, crd_L)` at buffers `2L + 1` and `2L + 2`,
    /// with level `L` holding coordinates on dimension `mode_order[L]` (`csf.md`).
    Csf {
        /// The permutation mapping a tree level to the logical dimension it stores.
        mode_order: Vec<u32>,
    },
}

/// What the scatter does to each stored value.
///
/// A sum type rather than [`Work`], because only two of that enum's four arms are
/// reachable here and an unreachable match arm in the run loop would be a branch no test
/// can cover. The quantized arms are refused in [`Scatter::plan`], where the reason can
/// be stated once.
#[derive(Debug, Clone)]
enum Leaf {
    /// The stored bits move unchanged.
    Move,
    /// Each value is decoded, converted and re-encoded
    /// (`element-types.md § Conversion Arithmetic`).
    Cast(Cast),
}

/// A planned materialisation: a sparse source's entries scattered into a dense target.
#[derive(Debug, Clone)]
pub(crate) struct Scatter {
    /// Logical dimensions, which are also the output cover: a materialisation writes
    /// every logical element exactly once, there being no broadcast target to collapse
    /// (refused at plan time).
    dims: Vec<u64>,
    /// Stored entries the source's layout declares. Authoritative for sizing and
    /// addressing, and a stored zero counts towards it
    /// (`memory-layout.md` § Stored Entries and `nnz`).
    nnz: u64,
    /// How the index structure enumerates those entries.
    index: IndexStructure,
    /// The `values` buffer's geometry: `nnz` contiguous elements at offset 0.
    ///
    /// A [`Geometry`] rather than a width and a count, so that the values buffer's own
    /// address arithmetic is proved by the same construction every other address in this
    /// crate is — including the packing-group rounding its byte size needs for a 6-bit
    /// element type (`coo.md` § Buffer Size).
    values: Geometry,
    /// The destination's geometry.
    dst: Geometry,
    /// What each stored value becomes.
    leaf: Leaf,
    /// Elements in the output cover.
    total: u64,
}

impl Scatter {
    /// Plans a materialisation of `source` into a dense destination, or refuses the pair.
    ///
    /// Everything a sparse *source* must satisfy is checked here: that its layout is one
    /// this version enumerates, that its buffer table is large enough for the entries it
    /// declares, that every buffer is host memory, and that its `byte_offset` is the zero
    /// every sparse layout requires. What is *not* checked here is the index structures
    /// themselves — those are data, and the run reads them.
    pub(crate) fn plan(
        source: &TensorDescriptor,
        dst: Geometry,
        work: Work,
        src_width: ElementWidth,
    ) -> Result<Self> {
        let shape = &source.shape;
        let dims = shape.dims().to_vec();
        let leaf = match work {
            Work::Move => Leaf::Move,
            Work::Cast(cast) => Leaf::Cast(cast),
            Work::Dequantize(_) | Work::Quantize(_) => {
                return Err(Error::UnsupportedConversion {
                    from: format!("a quantized tensor in layout 0x{:02X}", source.layout.tag()),
                    to: "a dense layout".to_string(),
                    reason: "a quantization scheme's parameters are selected by the logical \
                             coordinate, which a sparse layout keeps in its index structures \
                             rather than in the order its values are stored, and \
                             `quantization.md` states no slot rule for one. Dequantizing a \
                             sparse tensor is the sparse-quantization pass's business",
                })
            }
        };
        // A sparse layout's first element is reached through its index structures, so
        // there is no offset for one to sit at: every sparse layout requires `byte_offset`
        // to be 0, and honouring a non-zero one would invent an addressing rule the format
        // does not have. Refused here because `hurray-core` accepts such a descriptor
        // today (issue #350), which is one layer below where this belongs.
        if source.byte_offset != 0 {
            return Err(Error::SparseStructureInvalid {
                reason: format!(
                    "byte_offset is {}, and a sparse layout requires 0 — its first element \
                     is reached by its index structures, not at a fixed offset",
                    source.byte_offset
                ),
            });
        }
        let (nnz, index) = match &source.layout {
            LayoutDescriptor::Coo(l) => (
                l.nnz,
                IndexStructure::Coo {
                    is_sorted: l.is_sorted,
                },
            ),
            LayoutDescriptor::Csr(l) => (
                l.nnz,
                IndexStructure::Compressed {
                    compressed: 0,
                    stored: 1,
                },
            ),
            LayoutDescriptor::Csc(l) => (
                l.nnz,
                IndexStructure::Compressed {
                    compressed: 1,
                    stored: 0,
                },
            ),
            LayoutDescriptor::Csf(l) => (
                l.nnz,
                IndexStructure::Csf {
                    mode_order: l.mode_order.clone(),
                },
            ),
            // Unreachable through `plan`, which selects this engine on
            // `declared_stored_entries`; stated as a refusal rather than a panic because
            // the two are different modules and a future sparse tag would land here first.
            other => {
                return Err(Error::UnsupportedConversion {
                    from: format!("layout 0x{:02X}", other.tag()),
                    to: "a dense layout".to_string(),
                    reason: "this version materialises the COO, CSR, CSC and CSF layouts",
                })
            }
        };
        // The values buffer is `nnz` contiguous elements: a one-dimensional row-major
        // tensor, which is what gives its addresses the same proof every other address in
        // this crate has.
        let values = source_geometry(
            &[nnz],
            Addressing::affine(&[1], src_width.scale())?,
            0,
            src_width,
            None,
        )?;
        let required = buffer_requirements(&index, &dims, nnz, values.byte_extent())?;
        // Every sparse layout states an exact `buffer_count` — 2 for COO, 3 for CSR and
        // CSC, 2·rank+1 for CSF — and `hurray-core` enforces only the minimum, so a
        // descriptor with a buffer nothing references reaches here (finding H351-06).
        // Exact rather than "at least", which is also what the dense path requires of its
        // single buffer; the extra entries a quantized tensor carries are not this
        // conversion's case, a quantized sparse source being refused above.
        if source.buffers.len() != required.len() {
            return Err(Error::InputBufferCount {
                tensor: 0,
                expected: required.len(),
                found: source.buffers.len(),
            });
        }
        for (buffer, &needed) in required.iter().enumerate() {
            // `TensorDescriptor::new` rejects a table shorter than the layout's own
            // buffer count, so this is the bound that keeps the index honest rather than a
            // case a conforming descriptor reaches — and an error rather than an index,
            // this crate's library code raising no panic.
            let Some(handle) = source.buffers.get(buffer) else {
                return Err(Error::InputBufferCount {
                    tensor: 0,
                    expected: required.len(),
                    found: source.buffers.len(),
                });
            };
            if handle.device_tag() != DeviceTag::Cpu {
                return Err(Error::NonHostBuffer {
                    tensor: 0,
                    buffer,
                    device_tag: handle.device_tag(),
                });
            }
            let declared = handle.byte_size();
            match needed {
                Requirement::Unstated => {}
                Requirement::AtLeast(needed) if declared < needed => {
                    return Err(Error::SourceBufferTooSmall {
                        tensor: 0,
                        buffer,
                        needed,
                        declared,
                    })
                }
                // Not "too small": the specification permits no slack here, and naming the
                // refusal after the wrong direction sends a caller looking for more bytes.
                Requirement::Exactly(allowed) if declared > allowed => {
                    return Err(Error::SourceBufferOversize {
                        tensor: 0,
                        buffer,
                        allowed,
                        declared,
                    })
                }
                Requirement::Exactly(needed) if declared < needed => {
                    return Err(Error::SourceBufferTooSmall {
                        tensor: 0,
                        buffer,
                        needed,
                        declared,
                    })
                }
                Requirement::AtLeast(_) | Requirement::Exactly(_) => {}
            }
        }
        let total = if dims.contains(&0) {
            0
        } else {
            dims.iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or(hurray_core::Error::AddressOverflow)?
        };
        Ok(Self {
            dims,
            nnz,
            index,
            values,
            dst,
            leaf,
            total,
        })
    }

    /// Work items this conversion partitions into: one, always.
    ///
    /// A scatter writes an address its data chooses, so no partition of the entries
    /// bounds the destination bytes a worker touches, and two workers could read-modify-
    /// write one byte of a packed destination or race on the same element. Partitioning
    /// would mean bucketing the entries by output region first — a sort, which is the
    /// sparse-to-sparse pass's machinery rather than this one's.
    pub(crate) fn item_count(&self) -> usize {
        1
    }

    /// What a survey must establish about the stored values before the conversion may
    /// run, if anything.
    ///
    /// The zeros the fill writes need no gate of their own: zero is in every integer
    /// type's range and is a value of every float type this format has, so a gate that
    /// admits the stored values admits the materialised tensor.
    pub(crate) fn gate(&self) -> Option<Gate> {
        match &self.leaf {
            Leaf::Move => None,
            Leaf::Cast(cast) => cast.gate(),
        }
    }

    /// Establishes that no stored value is one the target element type cannot represent.
    ///
    /// The sparse counterpart of [`crate::remap::Remap::verify_representable`], and it
    /// reads the same thing in a different order: the stored values, in storage order,
    /// with the refusal reporting the **logical coordinate** rather than the entry's
    /// position, because that is what a caller can look up in its own tensor.
    pub(crate) fn verify_representable(&self, src: &[&[u8]]) -> Result<()> {
        let Leaf::Cast(cast) = &self.leaf else {
            return Ok(());
        };
        let Some(gate) = cast.gate() else {
            return Ok(());
        };
        let storage = cast.src_storage();
        let components = cast.components();
        let data = src[0];
        let mut coord = vec![0u64; self.dims.len()];
        let mut seen = self.duplicate_scratch()?;
        self.for_each_entry(src, &mut coord, &mut seen, &mut |entry, coord| {
            let at = address_of(&self.values, &[entry]);
            for component in 0..components {
                let Some(refused) = gate.refuse(storage.read(data, at, component)) else {
                    continue;
                };
                return Err(match refused {
                    Refused::OutOfRange(value) => Error::IntegerOutOfRange {
                        value,
                        index: coord.to_vec(),
                    },
                    Refused::BeyondCarrier(value) => Error::QuantizationValueBeyondCarrier {
                        value,
                        index: coord.to_vec(),
                    },
                    Refused::Nan | Refused::Infinite => Error::NonFiniteNotRepresentable {
                        found: if refused == Refused::Nan {
                            "a NaN"
                        } else {
                            "an infinity"
                        },
                        index: coord.to_vec(),
                    },
                });
            }
            Ok(())
        })
    }

    /// Walks the index structures and validates them, writing nothing.
    ///
    /// ADR-044 § 13's separate call: a run discovers a structural defect at the entry that
    /// carries it, mid-write, so a caller that needs all-or-nothing pays for this pass
    /// first and allocates nothing until it has passed. The checks are exactly the ones the
    /// run makes — one enumeration, one set of rules — so a structure this accepts is one
    /// the run will not refuse.
    pub(crate) fn validate_structure(&self, src: &[&[u8]]) -> Result<()> {
        let mut coord = vec![0u64; self.dims.len()];
        let mut seen = self.duplicate_scratch()?;
        self.for_each_entry(src, &mut coord, &mut seen, &mut |_, _| Ok(()))
    }

    /// Performs the materialisation: the fill, then the scatter.
    pub(crate) fn run<D: DestinationBytes>(&self, src: &[&[u8]], dst: &mut D) -> Result<RunReport> {
        // Reserved **before** the fill: an allocation that cannot be made is better reported
        // with the destination untouched, and a run that has already filled it leaves the
        // caller an unspecified buffer for a failure that had nothing to do with its data.
        let mut seen = self.duplicate_scratch()?;
        self.fill(dst);
        self.scatter(src, dst, &mut seen)?;
        // Every element of the output was written, and each is counted once: the entries
        // the scatter wrote had their zero written first, and a report of what a run
        // produced is not a count of how many times a byte was touched.
        Ok(RunReport::new(
            self.total,
            self.dst.width().volume_bytes(self.total),
        ))
    }

    /// Writes the zero every coordinate denotes across the whole output cover.
    ///
    /// Only what the cover addresses: a strided layout's gaps, the slack below a requested
    /// `byte_offset` and a padded layout's boundary tiles belong to no element, and this
    /// crate does not write bytes that belong to no element — a destination may be one
    /// region of a buffer holding other tensors.
    fn fill<D: DestinationBytes>(&self, dst: &mut D) {
        if let Some(width) = self.dst.width().packed() {
            // A packed element is a bit field, so a run of them is not a run of bytes: the
            // first and last bytes of any run can be shared with an element outside it.
            // Written one field at a time, as every other packed path in this crate is.
            let mut coord = vec![0u64; self.dims.len()];
            for _ in 0..self.total {
                packed::write(dst, address_of(&self.dst, &coord) as u64, width, 0);
                advance_index(&mut coord, &self.dims, 1);
            }
            // The unused tail bits of the final packing group MUST be zero
            // (`element-types.md`), and this is the one work item there is.
            packed::clear_tail(dst, self.dst.extent(), self.dst.padded_end());
            return;
        }
        let element_bytes = self.dst.width().scale() as usize;
        let mut coord = vec![0u64; self.dims.len()];
        let mut written = 0u64;
        while written < self.total {
            let at = address_of(&self.dst, &coord);
            // How many elements from here the target stores contiguously: one fill call
            // per run rather than per element, bounded by the run so that nothing between
            // two runs — a stride's gap, a tile boundary — is touched.
            let run = self.contiguous_run(&coord, self.total - written);
            dst.fill_zero_at(at, run as usize * element_bytes);
            advance_index(&mut coord, &self.dims, run);
            written += run;
        }
    }

    /// Elements from `coord` the destination stores contiguously, capped at `limit`.
    ///
    /// One for a rank-0 tensor, which has a single element and no axis to run along. No
    /// sparse layout admits one — every one of them forbids rank 0 — so this is the
    /// answer for a shape that cannot reach here rather than a case with a cost.
    fn contiguous_run(&self, coord: &[u64], limit: u64) -> u64 {
        let Some(last) = self.dims.len().checked_sub(1) else {
            return 1;
        };
        let axis_left = self.dims[last] - coord[last];
        self.dst
            .contiguous_run(last, coord[last], limit.min(axis_left))
    }

    /// Writes each stored entry at the address its coordinate has in the target.
    fn scatter<D: DestinationBytes>(
        &self,
        src: &[&[u8]],
        dst: &mut D,
        seen: &mut Option<Vec<(u64, u64)>>,
    ) -> Result<()> {
        let data = src[0];
        let mut coord = vec![0u64; self.dims.len()];
        match &self.leaf {
            Leaf::Move => match self.dst.width().packed() {
                Some(width) => self.for_each_entry(src, &mut coord, seen, &mut |entry, coord| {
                    let from = address_of(&self.values, &[entry]) as u64;
                    let to = address_of(&self.dst, coord) as u64;
                    packed::write(dst, to, width, packed::read(data, from, width));
                    Ok(())
                }),
                None => {
                    let element_bytes = self.dst.width().scale() as usize;
                    self.for_each_entry(src, &mut coord, seen, &mut |entry, coord| {
                        let from = address_of(&self.values, &[entry]);
                        let to = address_of(&self.dst, coord);
                        dst.write_at(to, &data[from..from + element_bytes]);
                        Ok(())
                    })
                }
            },
            Leaf::Cast(cast) => {
                let (from_storage, to_storage) = (cast.src_storage(), cast.dst_storage());
                let components = cast.components();
                self.for_each_entry(src, &mut coord, seen, &mut |entry, coord| {
                    let from = address_of(&self.values, &[entry]);
                    let to = address_of(&self.dst, coord);
                    for component in 0..components {
                        let bits = from_storage.read(data, from, component);
                        to_storage.write(dst, to, component, cast.convert(bits));
                    }
                    Ok(())
                })
            }
        }
    }

    /// Enumerates the stored entries in storage order, validating the index structure as
    /// it reads it.
    ///
    /// `coord` is the caller's scratch tuple, `rank` elements long, so that one
    /// enumeration allocates nothing per entry. Each call hands `f` an entry's position
    /// in the `values` buffer and its logical coordinate — bounds-checked against the
    /// shape before `f` sees it, which is what licenses the address formed from it.
    fn for_each_entry<F>(
        &self,
        src: &[&[u8]],
        coord: &mut [u64],
        seen: &mut Option<Vec<(u64, u64)>>,
        f: &mut F,
    ) -> Result<()>
    where
        F: FnMut(u64, &[u64]) -> Result<()>,
    {
        match &self.index {
            IndexStructure::Coo { is_sorted } => self.coo_entries(src, coord, *is_sorted, seen, f),
            IndexStructure::Compressed { compressed, stored } => {
                self.compressed_entries(src, coord, *compressed, *stored, f)
            }
            IndexStructure::Csf { mode_order } => {
                // An **empty** tree is validated rather than merely traversed, because
                // traversing it visits nothing: `pos_0` is `[0, 0]`, so the descent never
                // reaches a level below the root and a malformed `pos_1` is never read.
                //
                // What is checked is the **entries**, not the buffers' capacity. `csf.md`
                // states array *lengths* for `nnz = 0` unusually precisely, and a buffer is
                // routinely larger than the array stored in it — alignment and padding are
                // why. So slack above `pos_0[0..2]` and above each interior `pos_L[0]` is
                // legitimate and unexamined, while every entry those lengths name is read.
                // `csf.md § Storage Invariants` fixes every array for `nnz = 0` — each
                // interior `pos_L` is `[0]` — and its first entry is the observable part:
                // a buffer too short to hold one is refused by the read itself, and a
                // non-zero value says the level has children the root does not
                // (finding H351-05).
                if self.nnz == 0 {
                    // `pos_0` MUST be `[0, 0]`: with no stored entries no level holds a
                    // node, so a root claiming children is malformed even though the
                    // descent below would visit them, find no leaf, and agree with `nnz`.
                    let roots = read_index(src[1], 1, 1)?;
                    if roots != 0 {
                        return Err(Error::SparseStructureInvalid {
                            reason: format!(
                                "pos_0 is [0, {roots}] with no stored entries, and an empty \
                                 tree requires [0, 0] (csf.md § Storage Invariants)"
                            ),
                        });
                    }
                    for level in 1..mode_order.len() {
                        let buffer = 2 * level + 1;
                        let first = read_index(src[buffer], 0, buffer)?;
                        if first != 0 {
                            return Err(Error::SparseStructureInvalid {
                                reason: format!(
                                    "pos_{level}[0] is {first}, and an empty tree requires \
                                     every interior pointer array to be [0] \
                                     (csf.md § Storage Invariants)"
                                ),
                            });
                        }
                    }
                }
                let mut emitted = 0u64;
                self.csf_level(src, coord, mode_order, 0, 0, &mut emitted, f)?;
                // Invariant 3: the terminal `pos` entry of each level equals that level's
                // stored count, and the leaf level's is `nnz`. Checked as a total rather
                // than per level, because a descent that visited every node it was pointed
                // at and arrived at a different number of leaves is exactly what a
                // violation of that invariant looks like from here.
                if emitted != self.nnz {
                    return Err(Error::SparseStructureInvalid {
                        reason: format!(
                            "the tree reaches {emitted} leaves where this descriptor \
                             declares {} stored entries",
                            self.nnz
                        ),
                    });
                }
                Ok(())
            }
        }
    }

    /// COO: one index tuple per entry, in buffer 1 (`coo.md` § Storage Order).
    ///
    /// Duplicate coordinates are forbidden whatever the ordering (`coo.md` constraint 2),
    /// and ADR-044 § 13 puts a duplicated COO coordinate in the *invalid data* family —
    /// what a run raises rather than producing garbage. A sorted list gives the check for
    /// the price of the comparison its own order needs. An **unsorted** one does not, so it
    /// is paid for: the flat index of every entry is collected and sorted, which costs
    /// `nnz × 16` bytes and an `O(nnz log nnz)` pass. The cost is proportional to the
    /// *entries* rather than to the output, and `docs/impl/transcode-matrix.md` states it.
    fn coo_entries<F>(
        &self,
        src: &[&[u8]],
        coord: &mut [u64],
        is_sorted: bool,
        seen: &mut Option<Vec<(u64, u64)>>,
        f: &mut F,
    ) -> Result<()>
    where
        F: FnMut(u64, &[u64]) -> Result<()>,
    {
        let indices = src[1];
        let rank = coord.len() as u64;
        let mut previous = vec![0u64; coord.len()];
        for entry in 0..self.nnz {
            for (dim, coordinate) in coord.iter_mut().enumerate() {
                let at = entry * rank + dim as u64;
                *coordinate = read_index(indices, at, 1)?;
                self.check_in_bounds(entry, dim as u32, *coordinate)?;
            }
            if is_sorted && entry > 0 {
                // A sorted list is *strictly* increasing (constraint 3), so the tie is the
                // duplicate: one comparison answers both questions.
                match (*coord).cmp(previous.as_slice()) {
                    std::cmp::Ordering::Greater => {}
                    std::cmp::Ordering::Equal => {
                        return Err(Error::DuplicateSparseCoordinate { entry })
                    }
                    std::cmp::Ordering::Less => {
                        return Err(Error::SparseEntriesOutOfOrder { entry })
                    }
                }
                previous.copy_from_slice(coord);
            } else if is_sorted {
                previous.copy_from_slice(coord);
            }
            if let Some(seen) = seen.as_mut() {
                seen.push((self.flat_index(coord), entry));
            }
            f(entry, coord)?;
        }
        if let Some(seen) = seen.as_mut() {
            // Sorted by coordinate, so a repeat is an adjacent pair. The *later* entry in
            // storage order is the one named, which is what the sorted path reports too.
            seen.sort_unstable();
            if let Some(window) = seen.windows(2).find(|w| w[0].0 == w[1].0) {
                return Err(Error::DuplicateSparseCoordinate {
                    entry: window[0].1.max(window[1].1),
                });
            }
        }
        Ok(())
    }

    /// Room to remember every entry's coordinate, for the one enumeration whose own
    /// ordering does not reveal a repeat.
    ///
    /// `None` for a sorted list, which needs none, and for a list too short to repeat
    /// anything.
    ///
    /// **Three different failures, and only one of them is an allocation.** An entry count
    /// that fits a `usize` says nothing about whether its *bytes* do — two `uint64` per
    /// entry, against a Rust allocation ceiling of `isize::MAX` bytes — so the size is
    /// computed first ([`scratch_capacity`]) and the reservation is then fallible
    /// ([`Vec::try_reserve_exact`]). An entry count beyond the host, a byte count beyond it,
    /// and an allocator that cannot serve a representable request are three answers, and
    /// none of them may be a panic in library code (finding H351-10).
    ///
    /// **What it costs, measured against what the caller already holds.** Sixteen bytes per
    /// entry, where the `indices` buffer this reads is `nnz × rank × 8` — so for rank 2 and
    /// above the scratch is smaller than the index buffer already in memory, and at rank 1
    /// it is twice it. The cost is proportional to the entries, never to the index space, so
    /// a sparse tensor pays for its own entries and not for the dense tensor it describes —
    /// which bounds it without establishing that the allocation can be made.
    fn duplicate_scratch(&self) -> Result<Option<Vec<(u64, u64)>>> {
        let unordered = matches!(self.index, IndexStructure::Coo { is_sorted: false });
        if !unordered || self.nnz < 2 {
            return Ok(None);
        }
        let capacity = scratch_capacity(self.nnz, ADDRESSABLE_BYTES)?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(capacity)
            .map_err(|_| Error::AllocationFailed {
                // The product is the one `scratch_capacity` just proved fits the host.
                byte_size: capacity as u64 * SCRATCH_ENTRY_BYTES as u64,
                alignment: align_of::<(u64, u64)>() as u32,
            })?;
        Ok(Some(scratch))
    }

    /// The row-major position of `coord` in this tensor's index space.
    ///
    /// A coordinate compressed into one integer, so that a duplicate is an equality rather
    /// than a tuple comparison. The arithmetic cannot overflow: every coordinate is inside
    /// its own extent — `check_in_bounds` has run — so the result is below the element
    /// count, which `Scatter::plan` has already proved fits a `uint64`.
    #[inline]
    fn flat_index(&self, coord: &[u64]) -> u64 {
        coord
            .iter()
            .zip(self.dims.iter())
            .fold(0u64, |flat, (&c, &extent)| flat * extent + c)
    }

    /// CSR and CSC: a pointer array over one axis, one stored coordinate per entry
    /// (`csr.md` § Storage Invariants, `csc.md` § Storage Invariants).
    fn compressed_entries<F>(
        &self,
        src: &[&[u8]],
        coord: &mut [u64],
        compressed: usize,
        stored: usize,
        f: &mut F,
    ) -> Result<()>
    where
        F: FnMut(u64, &[u64]) -> Result<()>,
    {
        let indices = src[1];
        let pointers = src[2];
        let slices = self.dims[compressed];
        let mut start = read_index(pointers, 0, 2)?;
        if start != 0 {
            return Err(Error::SparseStructureInvalid {
                reason: format!("the pointer array starts at {start}, and it must start at 0"),
            });
        }
        for slice in 0..slices {
            let end = read_index(pointers, slice + 1, 2)?;
            if end < start {
                return Err(Error::SparseStructureInvalid {
                    reason: format!(
                        "the pointer array falls from {start} to {end} at index {}, and it \
                         must be non-decreasing",
                        slice + 1
                    ),
                });
            }
            if end > self.nnz {
                return Err(Error::SparseStructureInvalid {
                    reason: format!(
                        "pointer array entry {} is {end}, beyond the {} stored entries this \
                         descriptor declares",
                        slice + 1,
                        self.nnz
                    ),
                });
            }
            coord[compressed] = slice;
            let mut last = None;
            for entry in start..end {
                let along = read_index(indices, entry, 1)?;
                self.check_in_bounds(entry, stored as u32, along)?;
                if let Some(last) = last {
                    if along == last {
                        return Err(Error::DuplicateSparseCoordinate { entry });
                    }
                    if along < last {
                        return Err(Error::SparseEntriesOutOfOrder { entry });
                    }
                }
                coord[stored] = along;
                f(entry, coord)?;
                last = Some(along);
            }
            start = end;
        }
        if start != self.nnz {
            return Err(Error::SparseStructureInvalid {
                reason: format!(
                    "the pointer array ends at {start} where this descriptor declares {} \
                     stored entries",
                    self.nnz
                ),
            });
        }
        Ok(())
    }

    /// CSF: one level of the depth-first descent (`csf.md` § Iteration).
    ///
    /// `parent` is the node's index in the level above — `0` for the virtual root, whose
    /// `pos_0` is the two-entry array every CSF descriptor carries. The recursion is
    /// bounded by the tensor's rank, which `data-model.md` caps at 64.
    #[allow(clippy::too_many_arguments)]
    fn csf_level<F>(
        &self,
        src: &[&[u8]],
        coord: &mut [u64],
        mode_order: &[u32],
        level: usize,
        parent: u64,
        emitted: &mut u64,
        f: &mut F,
    ) -> Result<()>
    where
        F: FnMut(u64, &[u64]) -> Result<()>,
    {
        let (pos_buffer, crd_buffer) = (2 * level + 1, 2 * level + 2);
        let pos = src[pos_buffer];
        let start = read_index(pos, parent, pos_buffer)?;
        let end = read_index(pos, parent + 1, pos_buffer)?;
        if parent == 0 && start != 0 {
            return Err(Error::SparseStructureInvalid {
                reason: format!("pos_{level}[0] is {start}, and it must be 0"),
            });
        }
        if end < start {
            return Err(Error::SparseStructureInvalid {
                reason: format!(
                    "pos_{level} falls from {start} to {end} at index {}, and it must be \
                     non-decreasing",
                    parent + 1
                ),
            });
        }
        let dim = mode_order[level] as usize;
        let leaf = level + 1 == mode_order.len();
        let mut last = None;
        for node in start..end {
            let along = read_index(src[crd_buffer], node, crd_buffer)?;
            // A node index is an entry index at the leaf level, and that is the number the
            // refusal names there; above the leaves it is the position in `crd_L`, which is
            // the closest thing to an entry such a node has.
            self.check_in_bounds(node, dim as u32, along)?;
            if let Some(last) = last {
                if along == last {
                    return Err(Error::DuplicateSparseCoordinate { entry: node });
                }
                if along < last {
                    return Err(Error::SparseEntriesOutOfOrder { entry: node });
                }
            }
            coord[dim] = along;
            if leaf {
                if node >= self.nnz {
                    return Err(Error::SparseStructureInvalid {
                        reason: format!(
                            "leaf position {node} is beyond the {} stored entries this \
                             descriptor declares",
                            self.nnz
                        ),
                    });
                }
                f(node, coord)?;
                *emitted += 1;
            } else {
                self.csf_level(src, coord, mode_order, level + 1, node, emitted, f)?;
            }
            last = Some(along);
        }
        Ok(())
    }

    /// Refuses a coordinate outside the extent of the dimension it claims.
    ///
    /// **The** check the address proof in this module's documentation rests on, and the
    /// reason it is a method rather than four copies: every enumerator calls it before a
    /// coordinate reaches [`address_of`].
    #[inline]
    fn check_in_bounds(&self, entry: u64, dim: u32, coordinate: u64) -> Result<()> {
        let extent = self.dims[dim as usize];
        if coordinate >= extent {
            return Err(Error::SparseCoordinateOutOfBounds {
                entry,
                dim,
                coordinate,
                extent,
            });
        }
        Ok(())
    }
}

/// Bytes one duplicate-detection entry occupies: a `(flat index, entry)` pair.
const SCRATCH_ENTRY_BYTES: u128 = 2 * std::mem::size_of::<u64>() as u128;

/// The largest allocation Rust will make: `Vec` panics above it rather than returning.
const ADDRESSABLE_BYTES: u128 = isize::MAX as u128;

/// How many entries of scratch an unsorted list of `entries` needs, or the limit its bytes
/// exceed.
///
/// `limit` is a parameter so that the arithmetic can be tested against a synthetic host
/// without allocating anything: the boundary that matters is `isize::MAX` bytes, which no
/// test should approach.
///
/// Both bounds are real and they are different. A count of `2^27` entries fits a 32-bit
/// `usize` comfortably and needs 2 GiB of pairs, which is past that host's allocation
/// ceiling — so checking the count alone establishes nothing about the bytes. The product
/// is formed in `uint128`, where a `uint64` count times sixteen cannot overflow, and
/// narrowed once.
fn scratch_capacity(entries: u64, limit: u128) -> Result<usize> {
    let bytes = u128::from(entries) * SCRATCH_ENTRY_BYTES;
    if bytes > limit {
        return Err(Error::BeyondHostLimit {
            what: "the scratch an unsorted COO list needs to detect duplicate coordinates",
            value: bytes as i128,
            limit: limit as i128,
        });
    }
    // Implied by the bound above on every host whose `usize` is its pointer width, and
    // narrowed through `try_from` rather than cast, so that an exotic one refuses instead
    // of wrapping.
    usize::try_from(entries).map_err(|_| Error::BeyondHostLimit {
        what: "the stored-entry count",
        value: i128::from(entries),
        limit: usize::MAX as i128,
    })
}

/// Reads `uint64` entry `at` of a sparse index buffer, or reports the buffer too small.
///
/// Bounded on every read rather than once per buffer, and that is not belt and braces: a
/// CSF interior level's `pos` array is as long as the level above it has nodes, which is
/// a number living in *another* buffer — so for those arrays there is no size a plan could
/// have checked (`csf.md` § Buffer Size).
#[inline]
fn read_index(buffer: &[u8], at: u64, index: usize) -> Result<u64> {
    let start = at
        .checked_mul(INDEX_BYTES)
        .and_then(|at| usize::try_from(at).ok())
        .ok_or(hurray_core::Error::AddressOverflow)?;
    let bytes =
        buffer
            .get(start..start + INDEX_BYTES as usize)
            .ok_or(Error::SourceBufferTooSmall {
                tensor: 0,
                buffer: index,
                needed: (at + 1) * INDEX_BYTES,
                declared: buffer.len() as u64,
            })?;
    // The slice is exactly 8 bytes long, so the conversion cannot fail.
    Ok(u64::from_le_bytes(bytes.try_into().unwrap_or([0; 8])))
}

/// What a sparse layout requires of one of its buffers.
///
/// Three arms rather than an `Option<u64>`, because "no requirement stated" and "a
/// requirement of zero bytes exactly" are different answers and collapsing them is what let
/// an empty tensor carry unused storage (finding H351-06). `hurray-python`'s descriptor
/// validation keeps the same distinction with two further arms — an unsatisfiable
/// requirement and an incomputable one — which do not arise here: this crate's arithmetic
/// refuses an overflow rather than reporting it as a requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Requirement {
    /// At least this many bytes. Slack above it is legitimate — alignment and padding.
    AtLeast(u64),
    /// Exactly this many bytes, slack included in the refusal.
    Exactly(u64),
    /// The descriptor does not determine this buffer's size: a CSF interior level, whose
    /// length is a node count the buffers themselves carry. Those are the reads
    /// [`read_index`] bounds one at a time.
    Unstated,
}

/// The bytes each of a sparse layout's buffers must hold, in table order.
///
/// Computed here because neither `hurray-core` nor its decoder checks a sparse layout's
/// per-buffer sizes — the same arithmetic lives in `hurray-python`'s descriptor validation
/// and is to move into core (issue #349), which is where this will read it from instead.
fn buffer_requirements(
    index: &IndexStructure,
    dims: &[u64],
    nnz: u64,
    values_bytes: u64,
) -> Result<Vec<Requirement>> {
    let indices = |count: u64| -> Result<Requirement> {
        Ok(Requirement::AtLeast(
            count
                .checked_mul(INDEX_BYTES)
                .ok_or(hurray_core::Error::AddressOverflow)?,
        ))
    };
    // `data-model.md § Empty Tensors`: an empty tensor's data buffer is 0 bytes, and that
    // paragraph "permits no unused storage that a layout does not itself require" — only a
    // layout-defined physical extent displaces it, which no sparse layout has. So the
    // values buffer is sized *exactly* here, where every other buffer is a lower bound.
    // The index buffers are not the data buffer and keep their slack.
    let values = if dims.contains(&0) {
        Requirement::Exactly(values_bytes)
    } else {
        Requirement::AtLeast(values_bytes)
    };
    let mut requirements = vec![values];
    match index {
        IndexStructure::Coo { .. } => {
            let tuples = nnz
                .checked_mul(dims.len() as u64)
                .ok_or(hurray_core::Error::AddressOverflow)?;
            requirements.push(indices(tuples)?);
        }
        IndexStructure::Compressed { compressed, .. } => {
            requirements.push(indices(nnz)?);
            requirements.push(indices(
                dims[*compressed]
                    .checked_add(1)
                    .ok_or(hurray_core::Error::AddressOverflow)?,
            )?);
        }
        IndexStructure::Csf { mode_order } => {
            let levels = mode_order.len();
            for level in 0..levels {
                // `pos_0` is always two entries, and every interior level's length is a
                // node count living in the buffer above it; the leaf `crd` holds one entry
                // per stored entry. For an **empty** tree every interior `pos_L` is `[0]`
                // (`csf.md § Storage Invariants`), which is one entry rather than unstated
                // — and whose single value the enumeration then checks.
                requirements.push(match level {
                    0 => indices(2)?,
                    _ if nnz == 0 => indices(1)?,
                    _ => Requirement::Unstated,
                });
                requirements.push(if level + 1 == levels {
                    indices(nnz)?
                } else {
                    Requirement::Unstated
                });
            }
        }
    }
    Ok(requirements)
}

/// Whether `ty` has a zero, and whether its encoding is all-zero bits.
///
/// Both halves matter, and the match is exhaustive so that a new element type has to
/// answer the question rather than inherit an answer. Two types do not qualify, for
/// different reasons:
///
/// - **`float8_e8m0`** has no zero *at all*. It is an exponent-only scale type whose value
///   is `2^(bits - 127)` over `[0x01, 0xFE]`, and the patterns `0x00` and `0xFF` are
///   reserved: `element-types.md § Float8 Variants` forbids them as data values and
///   requires a reader meeting one to treat the descriptor as invalid. Writing the fill's
///   zero byte would manufacture exactly that pattern — which is why the specification also
///   excludes this type from `bool` → float, the other conversion that has to produce a
///   zero from nothing.
/// - An **extension** type's values are opaque to everything but the owner of the type, so
///   what its zero is, or whether it has one, is not something this crate can know
///   ([#348](https://github.com/pgillet/hurray/issues/348)).
///
/// Every other type qualifies: an integer's `0` and `false` are all-zero bits by
/// construction, and so is `+0.0` in every IEEE-style format the format defines —
/// `float128` and the sub-byte floats included — as is a complex `(+0.0, +0.0)`, whose two
/// components are each a zero.
///
/// Note what this does **not** restrict: moving such a tensor between *dense* layouts
/// writes no value its source did not hold, and stays supported for every type.
pub(crate) fn zero_is_known(ty: ElementType) -> bool {
    match ty {
        ElementType::Float16
        | ElementType::BFloat16
        | ElementType::Float32
        | ElementType::Float64
        | ElementType::Float128
        | ElementType::Float8E4M3
        | ElementType::Float8E5M2
        | ElementType::Float4E2M1
        | ElementType::Float6E2M3
        | ElementType::Float6E3M2
        | ElementType::Complex64
        | ElementType::Complex128
        | ElementType::Int8
        | ElementType::Int16
        | ElementType::Int32
        | ElementType::Int64
        | ElementType::Int4
        | ElementType::Int2
        | ElementType::Uint8
        | ElementType::Uint16
        | ElementType::Uint32
        | ElementType::Uint64
        | ElementType::Uint4
        | ElementType::Uint2
        | ElementType::Bool => true,
        ElementType::Float8E8M0 | ElementType::Extension(_) => false,
    }
}

/// Whether `shape` and `layout` describe a sparse tensor this engine enumerates.
pub(crate) fn is_sparse(layout: &LayoutDescriptor) -> bool {
    layout.declared_stored_entries().is_some()
}

/// The axes a dense target would broadcast, which a materialisation cannot serve.
///
/// A zero stride maps several logical coordinates onto one stored element, and what makes
/// that value-preserving is a survey establishing that the data repeats along the axis
/// (ADR-044 § 14b). For a sparse source the question is not the dense one — most of those
/// coordinates are not stored at all, so "the values repeat" is a statement about the
/// zeros as much as about the entries — and `docs/impl/transcode-matrix.md` defers it.
/// An axis of extent 1 is not a broadcast: nothing is repeated along it, and neither is
/// anything in a tensor with a zero extent, which has no logical coordinates at all.
pub(crate) fn broadcast_axes(strides: Option<&Vec<i64>>, dims: &[u64]) -> Vec<u32> {
    let Some(strides) = strides else {
        return Vec::new();
    };
    // An **empty** index space broadcasts nothing, and the canonical strides of a shape
    // with a zero extent carry a zero stride that is an artefact of that extent rather
    // than a broadcast: row-major over `[2, 0]` is `[0, 1]`. Reading one as a collapse
    // refused an ordinary materialisation of a conforming empty tensor (finding H351-04).
    // `Remap::collapsed_axes` has the same first line for the same reason.
    if dims.contains(&0) {
        return Vec::new();
    }
    strides
        .iter()
        .enumerate()
        .filter(|&(k, &stride)| stride == 0 && dims.get(k).is_some_and(|&d| d > 1))
        .map(|(k, _)| k as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three answers `scratch_capacity` distinguishes, at a synthetic host limit so the
    /// boundary can be tested without allocating anything (finding H351-10).
    #[test]
    fn scratch_capacity_separates_the_count_from_its_bytes() {
        // A representable count whose bytes fit: 1000 entries is 16 000 bytes.
        assert_eq!(scratch_capacity(1000, 16_000).unwrap(), 1000);

        // The same count one byte over the limit. The refusal names the *bytes*, not the
        // entries: an entry count that fits a `usize` says nothing about its allocation.
        match scratch_capacity(1000, 15_999).unwrap_err() {
            Error::BeyondHostLimit { value, limit, .. } => {
                assert_eq!((value, limit), (16_000, 15_999));
            }
            other => panic!("unexpected error: {other}"),
        }

        // The reviewer's boundary, as a 32-bit host would meet it: 2^27 entries is 2 GiB of
        // pairs, past an `isize::MAX` of 2^31 - 1, while the count itself fits a 32-bit
        // `usize` with room to spare.
        let thirty_two_bit = u128::from(i32::MAX as u32);
        match scratch_capacity(1 << 27, thirty_two_bit).unwrap_err() {
            Error::BeyondHostLimit { value, .. } => assert_eq!(value, 1 << 31),
            other => panic!("unexpected error: {other}"),
        }

        // And the arithmetic itself cannot overflow: the largest `uint64` count times
        // sixteen is exact in `uint128`, so the answer is a refusal rather than a wrap.
        match scratch_capacity(u64::MAX, ADDRESSABLE_BYTES).unwrap_err() {
            Error::BeyondHostLimit { value, .. } => {
                assert_eq!(value, u128::from(u64::MAX) as i128 * 16);
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    /// Only an unsorted COO list needs the scratch, and only one long enough to repeat
    /// something.
    #[test]
    fn only_an_unsorted_list_reserves_anything() {
        let scatter = |index: IndexStructure, nnz: u64| Scatter {
            dims: vec![4, 4],
            nnz,
            index,
            values: source_geometry(
                &[nnz],
                Addressing::affine(&[1], 4).unwrap(),
                0,
                ElementWidth::Bytes(4),
                None,
            )
            .unwrap(),
            dst: source_geometry(
                &[4, 4],
                Addressing::affine(&[4, 1], 4).unwrap(),
                0,
                ElementWidth::Bytes(4),
                None,
            )
            .unwrap(),
            leaf: Leaf::Move,
            total: 16,
        };
        let unsorted = IndexStructure::Coo { is_sorted: false };
        assert!(scatter(unsorted.clone(), 2)
            .duplicate_scratch()
            .unwrap()
            .is_some());
        assert!(scatter(unsorted, 1).duplicate_scratch().unwrap().is_none());
        assert!(scatter(IndexStructure::Coo { is_sorted: true }, 9)
            .duplicate_scratch()
            .unwrap()
            .is_none());
        assert!(scatter(
            IndexStructure::Compressed {
                compressed: 0,
                stored: 1
            },
            9
        )
        .duplicate_scratch()
        .unwrap()
        .is_none());
    }
}
