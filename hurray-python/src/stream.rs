//! The streaming interchange format from Python (ADR-035).
//!
//! ```python
//! with hurray.StreamWriter(sock) as writer:
//!     for tensor in tensors:
//!         writer.write(tensor)
//!
//! for tensor in hurray.StreamReader(sock):
//!     ...                                    # each tensor as it arrives
//! ```
//!
//! ## Blocking, driving the sans-io core
//!
//! A stream object owns a `StreamReaderCore` or `StreamWriterCore` and drives it over
//! `std::io`, releasing the GIL around every transfer (ADR-041 § 9). ADR-035 § 1 gave
//! each stream a current-thread `tokio` runtime instead; the cores replace it, so no
//! async runtime is linked into the extension at all.
//!
//! ## Why `next_item`, not `next_tensor`
//!
//! `next_tensor` would hand back a composite *head* as though it were an ordinary
//! tensor — it owns no buffers — and then read the head's members as separate
//! top-level tensors. The caller would get a stream that decoded "successfully" while
//! silently losing the composition. `next_item` recognises the head and yields a
//! `hurray.Composite` (ADR-036), which is why one `next()` is one item whether that
//! item is a tensor or a whole composite tree.
//!
//! ## Streaming over a descriptor is Unix-only
//!
//! Paths, `bytes` and the in-memory sink work everywhere. Passing an object with
//! `fileno()` — a socket, a pipe, an open file — works on Unix and raises
//! `hurray.UnsupportedError` on Windows, where `fileno()` is a CRT descriptor for files
//! but a raw `SOCKET` for sockets (see issue #215).

#[cfg(unix)]
use std::os::fd::RawFd;

use std::io::{Read, Write};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule, PyTuple};

use hurray_io::stream::{StreamItem, StreamReaderOptions};

use crate::blocking::{StreamReaderDriver, StreamWriterDriver};
use crate::buffer::BufferStore;
use crate::composite::{composite_from_parts, owned_tree, with_stream_nodes};
use crate::device::Device;
use crate::dtype::Dtype;
use crate::errors::{FileError, InvalidDescriptorError, StreamError};
use crate::tensor::Tensor;

/// Any source the driver can read a stream from.
///
/// `Send` because every transfer runs inside a `py.detach`, whose closure must be.
type BoxedSource = Box<dyn Read + Send>;

/// Any sink the driver can write a stream to.
type BoxedSink = Box<dyn Write + Send>;

// ── Error mapping ─────────────────────────────────────────────────────────────

/// Maps a `hurray-io` error to the Python exception that describes it.
///
/// Three kinds, kept distinguishable so a caller can tell a broken peer from a broken
/// descriptor from a broken socket:
///
/// - framing — a truncated frame, a bad header, an oversized frame → `hurray.StreamError`
/// - descriptor — anything core rejected → `hurray.InvalidDescriptorError`
/// - transport — the underlying read or write failed → `hurray.FileError` (an `OSError`)
pub(crate) fn stream_err(e: hurray_io::Error) -> PyErr {
    match e {
        hurray_io::Error::Io(io) => FileError::new_err(io.to_string()),
        hurray_io::Error::Core(core) => InvalidDescriptorError::new_err(core.to_string()),
        other => StreamError::new_err(other.to_string()),
    }
}

// ── Transport resolution ──────────────────────────────────────────────────────

/// Duplicates `fd` so the stream owns a descriptor of its own.
///
/// Without the `dup` the stream would close the caller's descriptor out from under
/// them on `finish` — a socket handed to a writer would stop working the moment the
/// writer was done with it (ADR-035 § 3).
#[cfg(unix)]
pub(crate) fn dup_fd(fd: RawFd) -> PyResult<std::os::fd::OwnedFd> {
    // SAFETY: borrow_raw only asserts the descriptor is valid for this call; the clone
    // below is what takes ownership, and the borrow is dropped immediately after.
    let borrowed = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) };
    borrowed
        .try_clone_to_owned()
        .map_err(|e| FileError::new_err(format!("could not duplicate file descriptor {fd}: {e}")))
}

/// Adopts a duplicated descriptor as a `std::fs::File`.
///
/// `File`'s reads and writes are plain `read(2)`/`write(2)`, which work on a socket or a
/// pipe as well as on a regular file. A more specific type per descriptor kind would
/// require knowing which kind this is, and the caller gave us an integer.
#[cfg(unix)]
fn file_from_fd(fd: std::os::fd::OwnedFd) -> std::fs::File {
    std::fs::File::from(fd)
}

/// The transport behind an object with `fileno()`, or `None` if it has no descriptor.
///
/// `None` means "not this argument shape" and the caller goes on to try a path or bytes;
/// `Some(Err(..))` means the object *did* offer a descriptor that cannot be used.
///
/// Platform-split because a CPython `fileno()` is not one thing: on Unix it is a
/// descriptor `dup` clones and `File` adopts, while on Windows it is a CRT descriptor for
/// files but a raw `SOCKET` for sockets — two handle spaces that need different
/// conversions and different ownership rules. Guessing between them would hand back a
/// stream that reads garbage from the wrong handle, so the Windows build refuses the
/// argument and says why (see issue #215).
#[cfg(unix)]
fn transport_from_fileno(obj: &Bound<'_, PyAny>) -> Option<PyResult<std::fs::File>> {
    let fd = fileno_of(obj).ok()?;
    Some(dup_fd(fd).map(file_from_fd))
}

#[cfg(not(unix))]
fn transport_from_fileno(obj: &Bound<'_, PyAny>) -> Option<PyResult<std::fs::File>> {
    let _ = fileno_of(obj).ok()?;
    // Fully qualified: importing it at module scope would be an unused import on Unix,
    // which -D warnings rejects.
    Some(Err(crate::errors::UnsupportedError::new_err(
        "streaming to or from a file descriptor is Unix-only; \
         pass a path (or, for a reader, bytes) instead",
    )))
}

/// Resolves the `source` argument to something readable: a path, an object with
/// `fileno()`, or bytes.
fn resolve_source(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<BoxedSource> {
    if let Ok(data) = source.extract::<Vec<u8>>() {
        return Ok(Box::new(std::io::Cursor::new(data)));
    }
    if let Some(transport) = transport_from_fileno(source) {
        return Ok(Box::new(transport?));
    }
    let path: String = source.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "expected a path, bytes, or an object with fileno(); \
             an object without a file descriptor (io.BytesIO) must be passed as .getvalue()",
        )
    })?;
    let file = py
        .detach(|| std::fs::File::open(&path))
        .map_err(|e| FileError::new_err(format!("could not open {path}: {e}")))?;
    Ok(Box::new(file))
}

/// The file descriptor behind an object, if it has one.
///
/// `i32`, not `RawFd`: `fileno()` is a Python-level integer on every platform, and only
/// what [`transport_from_fileno`] does with it is platform-specific.
fn fileno_of(obj: &Bound<'_, PyAny>) -> PyResult<i32> {
    let fd = obj.call_method0("fileno")?.extract::<i32>()?;
    if fd < 0 {
        return Err(FileError::new_err(format!("fileno() returned {fd}")));
    }
    Ok(fd)
}

// ── In-memory sink ────────────────────────────────────────────────────────────

/// The sink behind `StreamWriter()` with no destination: an in-memory buffer the
/// writer hands back from `getvalue()`.
#[derive(Clone, Default)]
struct SharedBuffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl SharedBuffer {
    /// Copy out the bytes written so far, leaving the buffer intact.
    ///
    /// Not `mem::take`: `getvalue()` is named after `io.BytesIO.getvalue()`, which can be
    /// called twice. Draining made the second call return `b""` — and worse, made
    /// `list(StreamReader(writer.getvalue()))` after any earlier `getvalue()` read an
    /// empty stream and report a clean end of it, which is data loss wearing a success.
    fn snapshot(&self) -> Vec<u8> {
        match self.0.lock() {
            Ok(guard) => guard.clone(),
            // A poisoned lock means a writer thread panicked mid-write; the bytes are
            // not trustworthy, so report empty rather than a torn stream.
            Err(_) => Vec::new(),
        }
    }
}

impl Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self.0.lock() {
            Ok(mut guard) => {
                guard.extend_from_slice(buf);
                Ok(buf.len())
            }
            Err(_) => Err(std::io::Error::other("stream buffer poisoned")),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A buffer's raw parts, carried across a GIL release.
///
/// `Python::detach` requires a `Send` closure, and neither `PyRef` nor a raw pointer
/// is `Send`. The bytes themselves are stable for the duration of the call: the
/// caller holds a strong reference to the tensor that owns them, so releasing the GIL
/// cannot collect it, and no other thread has a path to the stores.
struct SendSlice(*const u8, usize);

// SAFETY: see the type's documentation — the pointee outlives the call, and only the
// detached thread reads it.
unsafe impl Send for SendSlice {}

// ── StreamReader ──────────────────────────────────────────────────────────────

/// Reads tensors from a Hurray stream, one at a time.
///
/// Iterating yields a `hurray.Tensor` per tensor on the wire and stops at a clean end
/// of stream. Nothing buffers the whole input: a tensor is available as soon as its
/// descriptor and buffers have arrived, which is the property the streaming format
/// exists for.
///
/// ## Sources
///
/// A filesystem path, an object with `fileno()` (a socket, a pipe, an open file), or
/// `bytes`. An object with no descriptor — `io.BytesIO` — should be passed as
/// `.getvalue()`.
///
/// The `fileno()` source is **Unix-only**; on Windows it raises
/// `hurray.UnsupportedError`, and a path or `bytes` works as usual.
///
/// ## Examples (Python)
///
/// ```python
/// import hurray
///
/// for tensor in hurray.StreamReader("tensors.hrry"):
///     print(tensor.shape, tensor.dtype)
/// ```
#[pyclass(name = "StreamReader", unsendable)]
pub struct StreamReader {
    inner: Option<StreamReaderDriver<BoxedSource>>,
}

#[pymethods]
impl StreamReader {
    /// Open a stream for reading.
    ///
    /// ## Limits
    ///
    /// The keyword arguments bound what a single frame may claim, which matters when the
    /// stream is not one you produced: a descriptor's length field is read before its
    /// contents, so a hostile one can ask a reader to allocate any amount it likes. They
    /// are keyword arguments rather than an options object because Python has keyword
    /// arguments.
    ///
    /// - `max_descriptor_bytes` — largest single descriptor. Default 16 MiB.
    /// - `max_buffer_bytes` — largest single buffer. Default unbounded, because a
    ///   legitimate tensor can be enormous; set it when the peer is not trusted.
    /// - `max_composite_depth` — deepest composite nesting. Default 64.
    /// - `cross_machine` — reject any buffer whose `sync_mode` is not `producer_synced`.
    ///   A device event or a stream handle means nothing on the far side of a network, so
    ///   a descriptor that carries one across is wrong; this refuses it on arrival rather
    ///   than leaving a consumer to wait on an event that does not exist.
    ///
    /// Exceeding a limit raises `hurray.StreamError`.
    ///
    /// ## Errors
    ///
    /// - `TypeError` — `source` is not a path, bytes, or an object with `fileno()`.
    /// - `hurray.FileError` — the path could not be opened, or `fileno()` failed.
    /// - `hurray.UnsupportedError` — `source` has a `fileno()` and the platform is not
    ///   Unix; pass a path or `bytes` there.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// reader = hurray.StreamReader(b"")     # an empty stream yields nothing
    /// assert list(reader) == []
    ///
    /// # Reading from a peer you do not control:
    /// guarded = hurray.StreamReader(
    ///     b"",
    ///     max_descriptor_bytes=1 << 20,     # 1 MiB
    ///     max_buffer_bytes=512 << 20,       # 512 MiB
    ///     cross_machine=True,
    /// )
    /// ```
    #[new]
    #[pyo3(signature = (
        source,
        *,
        max_descriptor_bytes = None,
        max_buffer_bytes = None,
        max_composite_depth = None,
        cross_machine = false,
    ))]
    pub fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        max_descriptor_bytes: Option<u64>,
        max_buffer_bytes: Option<u64>,
        max_composite_depth: Option<usize>,
        cross_machine: bool,
    ) -> PyResult<Self> {
        let boxed = resolve_source(py, source)?;
        // Start from core's defaults so an unset argument keeps whatever the format
        // considers sensible, rather than freezing today's numbers into this binding.
        let defaults = StreamReaderOptions::default();
        let options = StreamReaderOptions {
            max_descriptor_bytes: max_descriptor_bytes.unwrap_or(defaults.max_descriptor_bytes),
            max_buffer_bytes: max_buffer_bytes.unwrap_or(defaults.max_buffer_bytes),
            max_composite_depth: max_composite_depth.unwrap_or(defaults.max_composite_depth),
            enforce_cross_machine_sync: cross_machine,
        };
        Ok(Self {
            inner: Some(StreamReaderDriver::with_options(boxed, options)),
        })
    }

    /// Readers are iterators over the tensors in the stream.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// reader = hurray.StreamReader(b"")
    /// assert iter(reader) is reader
    /// ```
    pub fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// The next item — a `hurray.Tensor`, or a `hurray.Composite` when the stream
    /// carries one — or `StopIteration` at a clean end of stream.
    ///
    /// ## Errors
    ///
    /// - `hurray.StreamError` — a truncated or malformed frame.
    /// - `hurray.FileError` — the transport failed.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// reader = hurray.StreamReader(b"")
    /// assert next(reader, "done") == "done"
    /// ```
    pub fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(reader) = self.inner.as_mut() else {
            return Ok(None); // closed: iteration is over, not an error
        };

        // next_item, never next_tensor: a composite head owns no buffers, so
        // next_tensor would return it as an empty tensor and then surface its members
        // as top-level ones — a stream that "read fine" having lost the composition.
        let item = py.detach(|| reader.next_item()).map_err(stream_err)?;

        match item {
            None => Ok(None),
            Some(item) => Ok(Some(stream_item_to_py(py, item)?)),
        }
    }

    /// Readers are context managers, so the transport can be released promptly.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// with hurray.StreamReader(b"") as reader:
    ///     assert list(reader) == []
    /// ```
    pub fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Closes the stream, releasing the transport.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// reader = hurray.StreamReader(b"")
    /// reader.close()
    /// assert list(reader) == []      # a closed reader is simply exhausted
    /// ```
    #[pyo3(signature = (*_args))]
    pub fn __exit__(&mut self, _args: &Bound<'_, PyTuple>) -> bool {
        self.close();
        false // never suppress an exception
    }

    /// Release the transport now rather than at collection.
    pub fn close(&mut self) {
        self.inner = None;
    }
}

// ── StreamWriter ──────────────────────────────────────────────────────────────

/// Writes tensors to a Hurray stream, one at a time.
///
/// `finish` flushes the transport, and a caller who forgets it loses whatever was
/// still buffered — so the writer is a context manager and closing is automatic on the
/// happy path. `finish()` is also available explicitly, and is idempotent.
///
/// ## Destinations
///
/// A filesystem path, an object with `fileno()`, or nothing at all — in which case the
/// stream is built in memory and returned by `getvalue()`.
///
/// The `fileno()` destination is **Unix-only**; on Windows it raises
/// `hurray.UnsupportedError`, and a path or the in-memory form works as usual.
///
/// ## Examples (Python)
///
/// ```python
/// import hurray
///
/// with hurray.StreamWriter() as writer:
///     writer.write(hurray.Tensor(bytes(16), hurray.float32, [4]))
/// # writer.getvalue() holds the encoded stream
/// ```
#[pyclass(name = "StreamWriter", unsendable)]
pub struct StreamWriter {
    inner: Option<StreamWriterDriver<BoxedSink>>,
    /// Present only for an in-memory stream; holds the bytes `getvalue()` returns.
    memory: Option<SharedBuffer>,
    finished: bool,
}

#[pymethods]
impl StreamWriter {
    /// Open a stream for writing.
    ///
    /// With no destination the stream is built in memory; read it back with
    /// `getvalue()` after finishing.
    ///
    /// ## Errors
    ///
    /// - `TypeError` — `destination` is not a path or an object with `fileno()`.
    /// - `hurray.FileError` — the path could not be created, or `fileno()` failed.
    /// - `hurray.UnsupportedError` — `destination` has a `fileno()` and the platform is
    ///   not Unix; pass a path there, or omit it for an in-memory stream.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// writer = hurray.StreamWriter()        # in memory
    /// writer.finish()
    /// assert writer.getvalue() == b""       # an empty stream is empty
    /// ```
    #[new]
    #[pyo3(signature = (destination = None, *, cross_machine = false))]
    pub fn new(
        py: Python<'_>,
        destination: Option<&Bound<'_, PyAny>>,
        cross_machine: bool,
    ) -> PyResult<Self> {
        let (sink, memory): (BoxedSink, Option<SharedBuffer>) = match destination {
            None => {
                let buffer = SharedBuffer::default();
                (Box::new(buffer.clone()), Some(buffer))
            }
            Some(dest) => {
                if let Some(transport) = transport_from_fileno(dest) {
                    (Box::new(transport?), None)
                } else {
                    let path: String = dest.extract().map_err(|_| {
                        pyo3::exceptions::PyTypeError::new_err(
                            "expected a path or an object with fileno(); \
                             omit the argument to build the stream in memory",
                        )
                    })?;
                    let file = py
                        .detach(|| std::fs::File::create(&path))
                        .map_err(|e| FileError::new_err(format!("could not create {path}: {e}")))?;
                    (Box::new(file), None)
                }
            }
        };
        Ok(Self {
            inner: Some(if cross_machine {
                StreamWriterDriver::cross_machine(sink)
            } else {
                StreamWriterDriver::new(sink)
            }),
            memory,
            finished: false,
        })
    }

    /// Write one tensor, with every buffer its descriptor references.
    ///
    /// ## Errors
    ///
    /// - `hurray.StreamError` — the writer has already been finished.
    /// - `hurray.FileError` — the transport failed.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// with hurray.StreamWriter() as writer:
    ///     writer.write(hurray.Tensor(bytes(16), hurray.float32, [4]))
    /// ```
    pub fn write(&mut self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(composite) = item.extract::<PyRef<'_, crate::composite::Composite>>() {
            return self.write_composite(py, &composite);
        }
        let tensor = item.extract::<Bound<'_, Tensor>>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("expected a hurray.Tensor or a hurray.Composite")
        })?;
        let tensor = &tensor;
        let Some(writer) = self.inner.as_mut() else {
            return Err(StreamError::new_err(
                "this stream has been finished; create a new StreamWriter to write more",
            ));
        };

        let borrowed = tensor.borrow();
        let descriptor = borrowed.descriptor.clone();
        // The slices are handed across the GIL release as raw parts: a PyRef is not
        // Send, but the bytes it points at are stable for the whole call. See SendSlice.
        let raw: Vec<SendSlice> = borrowed
            .buffers()
            .map(|store| {
                // SAFETY: the GIL is held here; the store is alive and so is its base.
                let slice = unsafe { store.as_slice() };
                SendSlice(slice.as_ptr(), slice.len())
            })
            .collect();
        drop(borrowed);

        py.detach(move || {
            // SAFETY: `tensor` is a strong reference held for the whole call, so the
            // buffers cannot be freed while this runs — releasing the GIL does not
            // drop it, and nothing else can reach it to mutate the stores.
            let buffers: Vec<&[u8]> = raw
                .iter()
                .map(|s| unsafe { std::slice::from_raw_parts(s.0, s.1) })
                .collect();
            writer.write_tensor(&descriptor, &buffers)
        })
        .map_err(stream_err)
    }

    /// Emits a composite as head-then-members, the wire's own binding rule.
    fn write_composite(
        &mut self,
        py: Python<'_>,
        composite: &crate::composite::Composite,
    ) -> PyResult<()> {
        let Some(writer) = self.inner.as_mut() else {
            return Err(StreamError::new_err(
                "this stream has been finished; create a new StreamWriter to write more",
            ));
        };

        // Pull the whole tree out while the GIL is held: descriptors by value, buffers
        // as raw parts. The Python objects stay alive because `composite` borrows them.
        let tree = owned_tree(py, composite);

        py.detach(move || {
            // SAFETY: every slice points into a buffer owned by a tensor the caller's
            // composite still holds, so releasing the GIL cannot free any of them.
            with_stream_nodes(&tree.members, &[], &mut |members| {
                writer.write_composite(&tree.head, members)
            })
        })
        .map_err(stream_err)
    }

    /// Finish the stream, writing its terminator.
    ///
    /// Idempotent: finishing an already-finished stream is a no-op, so the explicit
    /// call and the context manager compose.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// writer = hurray.StreamWriter()
    /// writer.finish()
    /// writer.finish()                       # no-op, not an error
    /// ```
    pub fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        let Some(writer) = self.inner.take() else {
            return Ok(());
        };
        self.finished = true;
        py.detach(|| writer.finish())
            .map(|_sink| ())
            .map_err(stream_err)
    }

    /// The encoded stream, for a writer with no destination.
    ///
    /// Repeatable, like `io.BytesIO.getvalue()`: the bytes stay in the writer, so calling
    /// it twice returns the same stream both times.
    ///
    /// ## Errors
    ///
    /// - `hurray.StreamError` — this writer has a destination, so there is nothing to
    ///   return; the bytes went there.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// with hurray.StreamWriter() as writer:
    ///     writer.write(hurray.Tensor(bytes(16), hurray.float32, [4]))
    ///
    /// assert len(writer.getvalue()) > 0
    /// assert writer.getvalue() == writer.getvalue()
    /// ```
    pub fn getvalue(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let Some(memory) = self.memory.as_ref() else {
            return Err(StreamError::new_err(
                "this writer has a destination; its bytes were written there, \
                 not buffered in memory",
            ));
        };
        Ok(PyBytes::new(py, &memory.snapshot()).unbind())
    }

    /// Writers are context managers; the stream is finished on exit.
    ///
    /// ## Examples
    ///
    /// ```python
    /// import hurray
    ///
    /// with hurray.StreamWriter() as writer:
    ///     pass
    /// ```
    pub fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Finishes the stream on exit, so a caller cannot forget the terminator.
    #[pyo3(signature = (*_args))]
    pub fn __exit__(&mut self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<bool> {
        self.finish(py)?;
        Ok(false) // never suppress an exception
    }
}

// ── Conversion ────────────────────────────────────────────────────────────────

/// Builds the Python object for one decoded stream item.
///
/// A composite becomes a `hurray.Composite`, recursively — the reader has already
/// validated the tree through the same `CompositeValidator` the constructor uses, so
/// this path does not revalidate it.
pub(crate) fn stream_item_to_py(py: Python<'_>, item: StreamItem) -> PyResult<Py<PyAny>> {
    match item {
        StreamItem::Tensor(t) => stream_tensor_to_py(py, t.descriptor, t.buffers),
        StreamItem::Composite(c) => {
            let members = c
                .members
                .into_iter()
                .map(|m| stream_item_to_py(py, m))
                .collect::<PyResult<Vec<_>>>()?;
            composite_from_parts(py, c.head, members)
        }
    }
}

/// Builds a `hurray.Tensor` from a decoded stream tensor.
///
/// The buffers are **adopted**, not copied: each `Bytes` is the allocation the core read
/// into, already placed at the alignment its handle declares, and the tensor keeps it
/// (issue #253). The `Bytes` itself is the owner, so no Python object has to stand in as
/// one — which is what the copy this replaced was buying.
fn stream_tensor_to_py(
    py: Python<'_>,
    descriptor: hurray_core::TensorDescriptor,
    buffers: Vec<bytes::Bytes>,
) -> PyResult<Py<PyAny>> {
    if buffers.len() != descriptor.buffers.len() {
        return Err(InvalidDescriptorError::new_err(format!(
            "stream carried {} buffers but the descriptor declares {}",
            buffers.len(),
            descriptor.buffers.len()
        )));
    }

    let (device_tag, memory_class) = descriptor
        .buffers
        .first()
        .map(|b| (b.device_tag(), b.memory_class()))
        .unwrap_or((
            hurray_core::DeviceTag::Cpu,
            hurray_core::MemoryClass::Standard,
        ));

    let dtype_py = Py::new(
        py,
        Dtype {
            inner: descriptor.element_type,
        },
    )?;
    let device_py = Py::new(
        py,
        Device {
            tag: device_tag,
            memory_class,
            device_id: 0,
        },
    )?;

    let mut stores = buffers.into_iter().map(BufferStore::adopted);
    let buffer = match stores.next() {
        Some(b) => b,
        None => return Err(InvalidDescriptorError::new_err("tensor carries no buffers")),
    };
    let aux_buffers: Vec<BufferStore> = stores.collect();

    Ok(Py::new(
        py,
        Tensor {
            descriptor,
            buffer,
            aux_buffers,
            dtype_py,
            device_py,
        },
    )?
    .into_any())
}

// ── Registration ──────────────────────────────────────────────────────────────

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StreamReader>()?;
    m.add_class::<StreamWriter>()?;
    Ok(())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    use hurray_core::{
        buffer_size_bytes, layout::CompositeLayout, layout::CompositionRule, BufferHandle,
        DeviceTag, ElementType, LayoutDescriptor, Shape, ShardDescriptor, SyncMode,
        TensorDescriptor, MIN_BUFFER_ALIGNMENT,
    };
    use hurray_io::stream::CompositeNode;

    fn init() {
        pyo3::Python::initialize();
    }

    /// The conversion seam that does **not** run the direct constructor's buffer-size
    /// validation: a descriptor and its buffers arrive together off the wire, and a
    /// component view is then taken over whatever came with them.
    ///
    /// A COO descriptor claiming 2^62 stored entries is within its shape's coordinate
    /// count, so core accepts it, and its values buffer would need 2^64 bytes — which no
    /// `byte_size` can name. The borrowed-view guard is the thing standing between that
    /// descriptor and a consumer reading a 2^62-element `float32` array out of nothing.
    #[test]
    fn a_component_view_of_a_streamed_descriptor_must_have_an_establishable_extent() {
        use hurray_core::layout::CooLayout;

        init();
        pyo3::Python::attach(|py| {
            let _m = crate::tensor::tests::build_module(py);
            let handle = |bytes: u64| {
                BufferHandle::new(
                    bytes,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap()
            };
            // A struct literal, deliberately: `TensorDescriptor::new` now refuses this
            // descriptor — a `values` buffer for 2^62 `float32` entries needs more bytes
            // than a `uint64 byte_size` can name, so no buffer table can satisfy it
            // (issue #349). What this test is about is the *view* seam, which must refuse
            // on its own rather than inheriting the constructor's check: a descriptor that
            // reached this code without passing through it is exactly the case.
            let descriptor = TensorDescriptor {
                version_major: 1,
                version_minor: 0,
                element_type: ElementType::Float32,
                shape: Shape::new(vec![1 << 31, 1 << 31]).unwrap(),
                byte_offset: 0,
                layout: LayoutDescriptor::Coo(CooLayout::new(1 << 62, false)),
                buffers: vec![handle(0), handle(0)],
                quantization: None,
                shard: None,
                statistics: None,
                extension_type: None,
                composite_member: None,
            };

            let tensor = stream_tensor_to_py(
                py,
                descriptor,
                vec![bytes::Bytes::new(), bytes::Bytes::new()],
            )
            .expect("the seam itself does not size buffers");

            // Asking for the values is where the promise would be handed over, and the
            // refusal must come from the extent check rather than from something
            // incidental — so the message is asserted, not merely the failure.
            let err = tensor
                .bind(py)
                .getattr("values")
                .expect_err("a 2^62-element view over zero bytes must not be handed out");
            let message = err.value(py).to_string();
            assert!(message.contains("uint64"), "{message}");
        });
    }

    fn buf(byte_size: u64) -> BufferHandle {
        buf_aligned(byte_size, MIN_BUFFER_ALIGNMENT)
    }

    fn buf_aligned(byte_size: u64, alignment: u32) -> BufferHandle {
        BufferHandle::new(
            byte_size,
            alignment,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .expect("valid buffer handle")
    }

    fn composite_head(member_count: u32) -> TensorDescriptor {
        TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![8u64, 8]).expect("valid shape"),
            0,
            LayoutDescriptor::Composite(
                CompositeLayout::new(CompositionRule::Partition, member_count)
                    .expect("valid composite"),
            ),
            vec![],
            None,
            None,
            None,
            None,
        )
        .expect("valid head")
    }

    fn partition_member(offset: u64) -> TensorDescriptor {
        TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![8u64, 4]).expect("valid shape"),
            0,
            LayoutDescriptor::RowMajor,
            vec![buf(buffer_size_bytes(ElementType::Float32, 8 * 4))],
            None,
            Some(ShardDescriptor::new(vec![8, 8], vec![0, offset]).expect("valid shard")),
            None,
            None,
        )
        .expect("valid member")
    }

    /// Encodes a stream holding one valid partition composite.
    ///
    /// Built in Rust because Python cannot write one: `hurray.Tensor` has no way to
    /// express a buffer-less composite head, which is the same gap that makes the
    /// reader refuse composites in the first place.
    fn composite_stream() -> Vec<u8> {
        let head = composite_head(2);
        let (m0, m1) = (partition_member(0), partition_member(4));
        let d0 = vec![0xAAu8; 128];
        let d1 = vec![0xBBu8; 128];
        let b0: [&[u8]; 1] = [d0.as_slice()];
        let b1: [&[u8]; 1] = [d1.as_slice()];
        let members = vec![
            CompositeNode::Tensor {
                descriptor: &m0,
                buffers: &b0,
            },
            CompositeNode::Tensor {
                descriptor: &m1,
                buffers: &b1,
            },
        ];

        let mut writer = StreamWriterDriver::new(Vec::new());
        writer
            .write_composite(&head, &members)
            .expect("composite written");
        writer.finish().expect("stream finished")
    }

    /// The failure this guards against: `next_tensor` would return the head as an
    /// empty tensor and then surface its two members as top-level ones, so a caller
    /// would see **three** tensors and no error. One composite is one item.
    #[test]
    fn a_composite_arrives_as_one_item_not_three() {
        init();
        let wire = composite_stream();
        Python::attach(|py| {
            let bytes = pyo3::types::PyBytes::new(py, &wire);
            let mut reader = StreamReader::new(py, bytes.as_any(), None, None, None, false)
                .expect("reader opens");

            let first = reader
                .__next__(py)
                .expect("the composite decodes")
                .expect("one item");
            let composite = first
                .bind(py)
                .extract::<PyRef<'_, crate::composite::Composite>>()
                .expect("a composite, not a tensor");
            assert_eq!(composite.member_count(), 2);

            assert!(
                reader.__next__(py).expect("clean EOF").is_none(),
                "the members must not also appear as top-level items"
            );
        });
    }

    /// A read hands back the core's own destination, and so the alignment its handle
    /// declares (issue #253). Copying the payload out used to re-align it to 64, which
    /// made a 4096 declaration false of the bytes it described.
    #[test]
    fn a_read_adopts_the_core_destination_at_its_declared_alignment() {
        use hurray_core::PAGE_ALIGNMENT;

        init();
        let descriptor = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![8u64, 8]).expect("valid shape"),
            0,
            LayoutDescriptor::RowMajor,
            vec![buf_aligned(256, PAGE_ALIGNMENT)],
            None,
            None,
            None,
            None,
        )
        .expect("valid descriptor");

        let data = vec![0xCDu8; 256];
        let mut writer = StreamWriterDriver::new(Vec::new());
        writer
            .write_tensor(&descriptor, &[data.as_slice()])
            .expect("tensor written");
        let wire = writer.finish().expect("stream finished");

        Python::attach(|py| {
            let bytes = pyo3::types::PyBytes::new(py, &wire);
            let mut reader = StreamReader::new(py, bytes.as_any(), None, None, None, false)
                .expect("reader opens");
            let item = reader
                .__next__(py)
                .expect("the tensor decodes")
                .expect("one item");
            let tensor = item
                .bind(py)
                .extract::<PyRef<'_, Tensor>>()
                .expect("a tensor");

            assert!(
                matches!(tensor.buffer, BufferStore::Adopted { .. }),
                "the payload was copied instead of adopted"
            );
            assert_eq!(tensor.descriptor.buffers[0].alignment(), PAGE_ALIGNMENT);
            assert_eq!(
                tensor.buffer.as_ptr() as usize % PAGE_ALIGNMENT as usize,
                0,
                "the handle declares {PAGE_ALIGNMENT} over an address that does not satisfy it"
            );
            // SAFETY: Adopted variant; the `Bytes` owns the allocation.
            assert!(unsafe { tensor.buffer.as_slice() }
                .iter()
                .all(|&b| b == 0xCD));
        });
    }
}
