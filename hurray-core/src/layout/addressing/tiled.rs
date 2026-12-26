//! Tiled / blocked layout element offset computation.
//!
//! Spec: docs/spec/layouts/tiled.md § Element Address

use crate::layout::TiledLayout;
use crate::{Error, Result, Shape};

use super::col_major::col_major_offset;
use super::row_major::row_major_offset;
use super::{validate_index, ElementAddress};

impl ElementAddress for TiledLayout {
    fn element_offset(&self, index: &[u64], shape: &Shape) -> Result<u64> {
        validate_index(index, shape)?;
        if self.tile_shape.len() != shape.rank() {
            return Err(Error::IndexRankMismatch {
                index_rank: self.tile_shape.len(),
                shape_rank: shape.rank(),
            });
        }
        tiled_offset(self, index, shape.dims())
    }
}

/// Recursive tiled element offset computation.
///
/// `index` is the logical index into the tiled space; `dims` is the shape of
/// that space. Called recursively for `inner_layout == 0x04`.
fn tiled_offset(layout: &TiledLayout, index: &[u64], dims: &[u64]) -> Result<u64> {
    let rank = index.len();

    // 1. Tile index and intra-tile index per dimension.
    let mut tile_idx = vec![0u64; rank];
    let mut intra_idx = vec![0u64; rank];
    for k in 0..rank {
        tile_idx[k] = index[k] / layout.tile_shape[k];
        intra_idx[k] = index[k] % layout.tile_shape[k];
    }

    // 2. Tile-grid shape: ceil(dims[k] / tile_shape[k]).
    let tile_grid_dims: Vec<u64> = dims
        .iter()
        .zip(layout.tile_shape.iter())
        .map(|(&s, &t)| s.div_ceil(t))
        .collect();

    // 3. Linear tile number (in tile units).
    let tile_number: i64 = match layout.outer_layout {
        0x01 => row_major_offset(&tile_idx, &tile_grid_dims)? as i64,
        0x02 => col_major_offset(&tile_idx, &tile_grid_dims)? as i64,
        0x03 => strided_offset(
            &tile_idx,
            layout.outer_strides.as_ref().unwrap().strides.as_slice(),
        )?,
        _ => unreachable!("outer_layout validated in TiledLayout::new"),
    };

    // 4. Total elements per tile.
    let tile_size: i64 = layout.tile_shape.iter().try_fold(1i64, |acc, &d| {
        acc.checked_mul(d as i64).ok_or(Error::AddressOverflow)
    })?;

    // 5. Intra-tile element offset.
    let intra_offset: i64 = match layout.inner_layout {
        0x01 => row_major_offset(&intra_idx, &layout.tile_shape)? as i64,
        0x02 => col_major_offset(&intra_idx, &layout.tile_shape)? as i64,
        0x03 => strided_offset(
            &intra_idx,
            layout.inner_strides.as_ref().unwrap().strides.as_slice(),
        )?,
        0x04 => {
            let inner = layout
                .inner_tiled
                .as_ref()
                .expect("inner_tiled is Some when inner_layout == 0x04");
            // Recursive call: index into the outer tile's index space.
            tiled_offset(inner, &intra_idx, &layout.tile_shape)? as i64
        }
        _ => unreachable!("inner_layout validated in TiledLayout::new"),
    };

    // 6. Final offset = tile_number × tile_size + intra_offset.
    let total = tile_number
        .checked_mul(tile_size)
        .ok_or(Error::AddressOverflow)?
        .checked_add(intra_offset)
        .ok_or(Error::AddressOverflow)?;

    Ok(total as u64)
}

/// Computes a strided linear offset from an index and a stride slice (in `i64`).
///
/// Used for both outer (tile-grid) and inner (within-tile) strided layouts.
fn strided_offset(idx: &[u64], strides: &[i64]) -> Result<i64> {
    let mut sum: i64 = 0;
    for k in 0..idx.len() {
        let term = (idx[k] as i64)
            .checked_mul(strides[k])
            .ok_or(Error::AddressOverflow)?;
        sum = sum.checked_add(term).ok_or(Error::AddressOverflow)?;
    }
    Ok(sum)
}

/// The per-axis element-offset contributions of a tiled layout.
///
/// Tiled addressing is **separable**: `tiled.md § Element Address` derives both the tile
/// index `floor(i_k / tile_shape[k])` and the intra-tile index `i_k mod tile_shape[k]`
/// from `i_k` alone, and both the outer and the inner order sum per-axis terms. So
/// `element_offset(idx) == Σ_k tables[k][idx[k]]`, and recursion preserves that — a nested
/// tiling is the same construction over the tile's own index space.
///
/// Entries are non-negative unless the layout declares negative outer or inner strides,
/// which `tiled.md` permits (both are `int64`).
///
/// # Allocation
///
/// One table of `dims[k]` entries per axis, and **nothing proportional to the tile
/// shape**: an affine inner order contributes `intra × stride`, which is arithmetic rather
/// than a table, so a tile far larger than the tensor costs nothing. A nested tiling does
/// need its own tables, and they are built only for the intra-tile indices this level can
/// actually reach — `min(tile_shape[k], dims[k])` — so the peak is bounded by the final
/// size rather than by the tile geometry.
///
/// # Errors
///
/// - [`Error::IndexRankMismatch`] — `tile_shape.len()` does not equal the shape rank.
/// - [`Error::AddressOverflow`] — a tile count, a tile size or an offset overflows
///   `int64`.
/// - [`Error::AddressTableTooLarge`] — a table does not fit in memory.
pub(crate) fn axis_offsets(layout: &TiledLayout, dims: &[u64]) -> Result<Vec<Vec<i64>>> {
    axis_offsets_within(layout, dims, dims)
}

/// How an inner layout contributes an intra-tile offset.
///
/// The distinction is about memory, not about addressing: an affine order is a stride per
/// axis, so tabulating it would allocate `tile_shape[k]` entries to store a multiplication.
enum Inner {
    /// `intra × strides[k]`, for `inner_layout` in {`0x01`, `0x02`, `0x03`}.
    Affine(Vec<i64>),
    /// A nested tiling's own per-axis tables, for `inner_layout == 0x04`.
    Tables(Vec<Vec<i64>>),
}

impl Inner {
    /// The contribution of intra-tile index `intra` on axis `k`.
    fn at(&self, k: usize, intra: u64) -> Result<i64> {
        match self {
            Self::Affine(strides) => i64::try_from(intra)
                .map_err(|_| Error::AddressOverflow)?
                .checked_mul(strides[k])
                .ok_or(Error::AddressOverflow),
            Self::Tables(tables) => Ok(tables[k][intra as usize]),
        }
    }
}

/// `axis_offsets`, with the table lengths bounded by what the caller can present.
///
/// `dims` determines the *addressing* — the tile grid comes from it — while `reachable[k]`
/// says how many leading indices on axis `k` a caller can actually index with, which is
/// what the tables are sized for. The two differ only under recursion: a nested tiling
/// addresses the whole tile shape, but a tensor smaller than its own tile never presents
/// the upper intra-tile indices.
fn axis_offsets_within(
    layout: &TiledLayout,
    dims: &[u64],
    reachable: &[u64],
) -> Result<Vec<Vec<i64>>> {
    let rank = dims.len();
    if layout.tile_shape.len() != rank {
        return Err(Error::IndexRankMismatch {
            index_rank: layout.tile_shape.len(),
            shape_rank: rank,
        });
    }
    debug_assert_eq!(reachable.len(), rank);

    // The tile grid: ceil(dims[k] / tile_shape[k]), per § Boundary Padding.
    let grid: Vec<u64> = dims
        .iter()
        .zip(layout.tile_shape.iter())
        .map(|(&s, &t)| s.div_ceil(t))
        .collect();

    let outer_strides = match layout.outer_layout {
        0x01 => row_major_strides(&grid)?,
        0x02 => col_major_strides(&grid)?,
        0x03 => layout
            .outer_strides
            .as_ref()
            .expect("outer_strides is Some when outer_layout == 0x03")
            .strides
            .clone(),
        _ => unreachable!("outer_layout validated in TiledLayout::new"),
    };
    if outer_strides.len() != rank {
        return Err(Error::IndexRankMismatch {
            index_rank: outer_strides.len(),
            shape_rank: rank,
        });
    }

    let tile_size: i64 = layout.tile_shape.iter().try_fold(1i64, |acc, &d| {
        acc.checked_mul(i64::try_from(d).map_err(|_| Error::AddressOverflow)?)
            .ok_or(Error::AddressOverflow)
    })?;

    let inner = match layout.inner_layout {
        0x01 => Inner::Affine(row_major_strides(&layout.tile_shape)?),
        0x02 => Inner::Affine(col_major_strides(&layout.tile_shape)?),
        0x03 => {
            let strides = &layout
                .inner_strides
                .as_ref()
                .expect("inner_strides is Some when inner_layout == 0x03")
                .strides;
            if strides.len() != rank {
                return Err(Error::IndexRankMismatch {
                    index_rank: strides.len(),
                    shape_rank: rank,
                });
            }
            Inner::Affine(strides.clone())
        }
        0x04 => {
            let nested = layout
                .inner_tiled
                .as_ref()
                .expect("inner_tiled is Some when inner_layout == 0x04");
            // The nested tiling addresses the outer tile's index space, so its own dims
            // are this level's tile shape — but a tensor smaller than its tile never
            // reaches the tile's upper indices, and the tables are sized for that.
            let within: Vec<u64> = layout
                .tile_shape
                .iter()
                .zip(reachable.iter())
                .map(|(&tile, &reach)| tile.min(reach))
                .collect();
            Inner::Tables(axis_offsets_within(nested, &layout.tile_shape, &within)?)
        }
        _ => unreachable!("inner_layout validated in TiledLayout::new"),
    };

    let mut tables = Vec::with_capacity(rank);
    for k in 0..rank {
        let mut table = table_of(reachable[k], k)?;
        for i in 0..reachable[k] {
            let tile =
                i64::try_from(i / layout.tile_shape[k]).map_err(|_| Error::AddressOverflow)?;
            let intra = i % layout.tile_shape[k];
            let offset = tile
                .checked_mul(outer_strides[k])
                .and_then(|tiles| tiles.checked_mul(tile_size))
                .ok_or(Error::AddressOverflow)?
                .checked_add(inner.at(k, intra)?)
                .ok_or(Error::AddressOverflow)?;
            table.push(offset);
        }
        tables.push(table);
    }
    Ok(tables)
}

/// An empty table with room for `entries`, reserved **fallibly**.
///
/// A table holds one `int64` per logical index along one axis, and a descriptor can name a
/// dimension no machine can hold a table for. `Vec::with_capacity` would abort the process
/// there; this returns an error a caller planning against an untrusted descriptor can
/// handle.
pub(crate) fn table_of(entries: u64, axis: usize) -> Result<Vec<i64>> {
    let too_large = || Error::AddressTableTooLarge {
        axis: axis as u32,
        entries,
    };
    let entries = usize::try_from(entries).map_err(|_| too_large())?;
    let mut table = Vec::new();
    table.try_reserve_exact(entries).map_err(|_| too_large())?;
    Ok(table)
}

/// The number of elements a buffer must hold for a tiled layout, per
/// `tiled.md § Boundary Padding`, or `None` when that formula does not describe the
/// layout.
///
/// The formula is `product(num_tiles) × product(tile_shape)`, and it assumes each tile
/// occupies exactly `product(tile_shape)` consecutive elements, laid down one after
/// another. Three variants the descriptor can express break that assumption, and for them
/// the specification states no size at all:
///
/// - **a strided outer layout** — the outer strides are arbitrary `int64` in tile units,
///   so tiles may be spaced apart (the buffer is larger) or overlap (there is no valid
///   size);
/// - **a strided inner layout** — the intra-tile strides may reach beyond
///   `product(tile_shape)`, so a tile overruns its own slot;
/// - **a recursive inner tiling whose tile shape does not divide this level's** — the
///   nested tiling pads *inside* the tile, so the tile needs more than
///   `product(tile_shape)` elements and consecutive tiles overlap.
///
/// `None` is therefore "the specification does not size this", not "this layout is
/// invalid": its addressing is still well defined by [`axis_offsets`]. What a caller does
/// about it is the caller's policy.
///
/// # Errors
///
/// [`Error::AddressOverflow`] — the tile count or the element total overflows `uint64`.
pub(crate) fn buffer_elements(layout: &TiledLayout, dims: &[u64]) -> Result<Option<u64>> {
    // An empty tensor has no elements and so needs no storage, whatever the tiling: the
    // tile grid of a zero extent is itself empty (`data-model.md § Shape`). Asked BEFORE
    // the sizing question, because that question is about where non-empty tiles sit — a
    // strided tile grid over an empty tensor has no tiles to place, so the extent is
    // settled even though the specification does not size the non-empty case (#289).
    if dims.contains(&0) {
        return Ok(Some(0));
    }
    if !buffer_size_is_specified(layout) {
        return Ok(None);
    }
    let mut total: u64 = 1;
    for (&dim, &tile) in dims.iter().zip(layout.tile_shape.iter()) {
        total = total
            .checked_mul(dim.div_ceil(tile))
            .and_then(|tiles| tiles.checked_mul(tile))
            .ok_or(Error::AddressOverflow)?;
    }
    Ok(Some(total))
}

/// Whether `tiled.md`'s buffer-size formula describes this layout, at every nesting level.
///
/// See [`buffer_elements`] for what each rejected variant does to the formula.
fn buffer_size_is_specified(layout: &TiledLayout) -> bool {
    if !matches!(layout.outer_layout, 0x01 | 0x02) {
        return false;
    }
    match layout.inner_layout {
        0x01 | 0x02 => true,
        0x04 => match layout.inner_tiled.as_ref() {
            Some(inner) => {
                let divides = inner
                    .tile_shape
                    .iter()
                    .zip(layout.tile_shape.iter())
                    .all(|(&inner_tile, &tile)| inner_tile > 0 && tile % inner_tile == 0);
                divides && buffer_size_is_specified(inner)
            }
            None => false,
        },
        _ => false,
    }
}

/// Row-major strides of `dims`, in elements (`row-major.md § Element Address`).
fn row_major_strides(dims: &[u64]) -> Result<Vec<i64>> {
    let mut strides = vec![0i64; dims.len()];
    let mut acc: i64 = 1;
    for k in (0..dims.len()).rev() {
        strides[k] = acc;
        acc = acc
            .checked_mul(i64::try_from(dims[k]).map_err(|_| Error::AddressOverflow)?)
            .ok_or(Error::AddressOverflow)?;
    }
    Ok(strides)
}

/// Column-major strides of `dims`, in elements (`column-major.md § Element Address`).
fn col_major_strides(dims: &[u64]) -> Result<Vec<i64>> {
    let mut strides = vec![0i64; dims.len()];
    let mut acc: i64 = 1;
    for k in 0..dims.len() {
        strides[k] = acc;
        acc = acc
            .checked_mul(i64::try_from(dims[k]).map_err(|_| Error::AddressOverflow)?)
            .ok_or(Error::AddressOverflow)?;
    }
    Ok(strides)
}

/// Per-axis offset tables of an affine stride vector over `dims`: `table[k][i] = i × s_k`.
pub(crate) fn strided_axis_offsets(dims: &[u64], strides: &[i64]) -> Result<Vec<Vec<i64>>> {
    debug_assert_eq!(dims.len(), strides.len());
    let mut tables = Vec::with_capacity(dims.len());
    for (k, (&dim, &stride)) in dims.iter().zip(strides.iter()).enumerate() {
        let mut table = table_of(dim, k)?;
        for i in 0..dim {
            let i = i64::try_from(i).map_err(|_| Error::AddressOverflow)?;
            table.push(i.checked_mul(stride).ok_or(Error::AddressOverflow)?);
        }
        tables.push(table);
    }
    Ok(tables)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{InnerStrides, OuterStrides, TiledLayout};
    use crate::Shape;

    // Spec docs/spec/layouts/tiled.md § Element Address:
    //
    // shape [6,8], tile_shape [2,4], outer=row-major (0x01), inner=row-major (0x01).
    //
    // Element [3,5]:
    //   tile_idx    = [3/2, 5/4] = [1, 1]
    //   intra_idx   = [3%2, 5%4] = [1, 1]
    //   tile_grid   = [6/2, 8/4] = [3, 2]
    //   tile_number = row_major([1,1], [3,2]) = 1*2+1 = 3
    //   tile_size   = 2*4 = 8
    //   intra_offset= row_major([1,1], [2,4]) = 1*4+1 = 5
    //   final       = 3*8 + 5 = 29
    #[test]
    fn tiled_spec_example() {
        let layout = TiledLayout::new(vec![2, 4], 0x01, 0x01, None, None, None).unwrap();
        let shape = Shape::new(vec![6, 8]).unwrap();
        assert_eq!(layout.element_offset(&[3, 5], &shape).unwrap(), 29);
    }

    // First element [0,0] is always at offset 0.
    #[test]
    fn tiled_first_element() {
        let layout = TiledLayout::new(vec![2, 4], 0x01, 0x01, None, None, None).unwrap();
        let shape = Shape::new(vec![6, 8]).unwrap();
        assert_eq!(layout.element_offset(&[0, 0], &shape).unwrap(), 0);
    }

    // Last element [5,7] in shape [6,8], tile [2,4], row-major / row-major:
    //   tile_idx    = [5/2, 7/4] = [2, 1]
    //   intra_idx   = [5%2, 7%4] = [1, 3]
    //   tile_grid   = [3, 2]
    //   tile_number = row_major([2,1],[3,2]) = 2*2+1 = 5
    //   tile_size   = 8
    //   intra_offset= row_major([1,3],[2,4]) = 1*4+3 = 7
    //   final       = 5*8 + 7 = 47
    #[test]
    fn tiled_last_element() {
        let layout = TiledLayout::new(vec![2, 4], 0x01, 0x01, None, None, None).unwrap();
        let shape = Shape::new(vec![6, 8]).unwrap();
        assert_eq!(layout.element_offset(&[5, 7], &shape).unwrap(), 47);
    }

    // Column-major inner layout:
    // shape [6,8], tile [2,4], outer=row-major (0x01), inner=col-major (0x02).
    //
    // Element [3,5]:
    //   tile_idx = [1,1], intra_idx = [1,1]
    //   tile_number = 3 (same as spec example, outer unchanged)
    //   tile_size   = 8
    //   intra_offset= col_major([1,1],[2,4]) = 1*1 + 1*2 = 3
    //   final       = 3*8 + 3 = 27
    #[test]
    fn tiled_col_major_inner() {
        let layout = TiledLayout::new(vec![2, 4], 0x01, 0x02, None, None, None).unwrap();
        let shape = Shape::new(vec![6, 8]).unwrap();
        assert_eq!(layout.element_offset(&[3, 5], &shape).unwrap(), 27);
    }

    // Recursive tiling:
    // shape [8,8], outer tile [4,4], outer=row-major, inner=tiled (0x04).
    // Inner tile [2,2], inner_outer=row-major, inner_inner=row-major.
    //
    // Element [3,5]:
    //   outer tile_idx  = [3/4, 5/4] = [0, 1]
    //   outer intra_idx = [3%4, 5%4] = [3, 1]
    //   outer tile_grid = [2, 2]
    //   outer tile_num  = row_major([0,1],[2,2]) = 0*2+1 = 1
    //   outer tile_size = 4*4 = 16
    //   inner (tile [2,2] in [4,4]):
    //     inner tile_idx  = [3/2, 1/2] = [1, 0]
    //     inner intra_idx = [3%2, 1%2] = [1, 1]
    //     inner tile_grid = [2, 2]
    //     inner tile_num  = row_major([1,0],[2,2]) = 1*2+0 = 2
    //     inner tile_size = 2*2 = 4
    //     inner intra     = row_major([1,1],[2,2]) = 1*2+1 = 3
    //     inner_offset    = 2*4 + 3 = 11
    //   final = 1*16 + 11 = 27
    #[test]
    fn tiled_recursive() {
        let inner = TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap();
        let outer =
            TiledLayout::new(vec![4, 4], 0x01, 0x04, None, None, Some(Box::new(inner))).unwrap();
        let shape = Shape::new(vec![8, 8]).unwrap();
        assert_eq!(outer.element_offset(&[3, 5], &shape).unwrap(), 27);
    }

    // Strided outer layout:
    // shape [4,4], tile [2,2], outer=strided (0x03) with strides [1,2],
    // inner=row-major.
    //
    // Element [2,3]:
    //   tile_idx  = [1, 1], intra_idx = [0, 1]
    //   tile_number = strided([1,1], strides=[1,2]) = 1*1 + 1*2 = 3
    //   tile_size   = 4
    //   intra_offset= row_major([0,1],[2,2]) = 0*2+1 = 1
    //   final       = 3*4 + 1 = 13
    #[test]
    fn tiled_strided_outer() {
        let outer_strides = OuterStrides::new(vec![1, 2]);
        let layout =
            TiledLayout::new(vec![2, 2], 0x03, 0x01, Some(outer_strides), None, None).unwrap();
        let shape = Shape::new(vec![4, 4]).unwrap();
        assert_eq!(layout.element_offset(&[2, 3], &shape).unwrap(), 13);
    }

    // Strided inner layout:
    // shape [4,4], tile [2,2], outer=row-major,
    // inner=strided (0x03) with strides [1,2] (col-major for 2×2 tile).
    //
    // Element [2,3]:
    //   tile_idx  = [1,1], intra_idx = [0,1]
    //   tile_number = row_major([1,1],[2,2]) = 1*2+1 = 3
    //   tile_size   = 4
    //   intra_offset= strided([0,1], strides=[1,2]) = 0*1 + 1*2 = 2
    //   final       = 3*4 + 2 = 14
    #[test]
    fn tiled_strided_inner() {
        let inner_strides = InnerStrides::new(vec![1, 2]);
        let layout =
            TiledLayout::new(vec![2, 2], 0x01, 0x03, None, Some(inner_strides), None).unwrap();
        let shape = Shape::new(vec![4, 4]).unwrap();
        assert_eq!(layout.element_offset(&[2, 3], &shape).unwrap(), 14);
    }

    // Error: tile_shape rank differs from shape rank.
    #[test]
    fn tiled_tile_shape_rank_mismatch() {
        let layout = TiledLayout::new(vec![2], 0x01, 0x01, None, None, None).unwrap();
        let shape = Shape::new(vec![6, 8]).unwrap();
        let err = layout.element_offset(&[3, 5], &shape).unwrap_err();
        assert!(
            matches!(err, Error::IndexRankMismatch { .. }),
            "expected IndexRankMismatch, got {err:?}"
        );
    }

    // Error: index out of bounds.
    #[test]
    fn tiled_index_out_of_range() {
        let layout = TiledLayout::new(vec![2, 4], 0x01, 0x01, None, None, None).unwrap();
        let shape = Shape::new(vec![6, 8]).unwrap();
        let err = layout.element_offset(&[6, 0], &shape).unwrap_err();
        assert!(
            matches!(err, Error::IndexOutOfRange { dim: 0, .. }),
            "expected IndexOutOfRange, got {err:?}"
        );
    }
}
