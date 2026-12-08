# buffer_support.pxi
#
# Fast ingestion of objects exposing the Python buffer protocol as a flat
# array of plain integers (array.array, numpy.ndarray, memoryview,
# bytes/bytearray, ...).
#
# Every supported buffer is decoded into a freshly allocated, host-order
# native array.  Decoding applies the buffer's own format (signedness, width
# and byte order) so that the storage layout never changes the meaning of
# the elements, and enforces exactly the same range rules as converting a
# list of the same Python integers through the regular path:
#   * negative values are an OverflowError for both 32- and 64-bit bitmaps;
#   * values outside [0, 2**32) are an OverflowError for BitMap.
# The decoded array is radix-sorted (when not already non-decreasing) so
# that CRoaring's bulk insertion uses its container-cache / append fast
# path.  Sorting only reorders the input; the resulting set is unchanged.
#
# NOTE: all hot loops below are written as explicit C `while` loops rather
# than `for ... in range(...)`.  abstract_bitmap.pxi keeps a legacy
# module-level `range = xrange` fallback (Python 2 era) which makes Cython
# resolve the name `range` through the module globals and compile such loops
# as generic Python iteration; the while loops stay tight C loops.

from cpython.buffer cimport (
    Py_buffer,
    PyObject_CheckBuffer,
    PyObject_GetBuffer,
    PyBuffer_Release,
    PyBUF_FORMAT,
    PyBUF_STRIDES,
)
from libc.stdint cimport uint16_t, uint32_t, uint64_t
from libc.stdlib cimport malloc, free
from libc.string cimport memset, memcpy


cdef struct BufferFormat:
    int supported        # 1 iff this is a plain fixed-width integer format
    int is_signed        # 1 for signed integer formats
    int src_big          # 1 iff element bytes are big-endian at decode time
    Py_ssize_t width     # element size in bytes (from Py_buffer.itemsize)


cdef inline bint _host_is_little_endian() noexcept:
    cdef uint16_t probe = 1
    return (<const unsigned char*>&probe)[0] == 1


cdef inline uint16_t _bswap16(uint16_t v) noexcept:
    return ((v & 0xFFu) << 8) | ((v >> 8) & 0xFFu)


cdef inline uint32_t _bswap32(uint32_t v) noexcept:
    return (((v & 0x000000FFu) << 24) |
            ((v & 0x0000FF00u) << 8) |
            ((v & 0x00FF0000u) >> 8) |
            ((v & 0xFF000000u) >> 24))


cdef inline uint64_t _bswap64(uint64_t v) noexcept:
    return (((v & 0x00000000000000FFULL) << 56) |
            ((v & 0x000000000000FF00ULL) << 40) |
            ((v & 0x0000000000FF0000ULL) << 24) |
            ((v & 0x00000000FF000000ULL) << 8) |
            ((v & 0x000000FF00000000ULL) >> 8) |
            ((v & 0x0000FF0000000000ULL) >> 24) |
            ((v & 0x00FF000000000000ULL) >> 40) |
            ((v & 0xFF00000000000000ULL) >> 56))


# Portable byte-wise decode of one element: `width` bytes at `p` in the
# declared order (`src_big` selects big- vs little-endian).  Correct on
# every host and alignment; used as the fallback for big-endian hosts and
# for the initial format-independent path.
cdef inline uint64_t _decode_integer(const char* p, Py_ssize_t width, int src_big) noexcept:
    cdef uint64_t value = 0
    cdef Py_ssize_t k = 0
    cdef unsigned char byte
    if src_big:
        while k < width:
            byte = (<const unsigned char*>p)[k]
            value = (value << 8) | <uint64_t>byte
            k += 1
    else:
        while k < width:
            byte = (<const unsigned char*>p)[k]
            value |= <uint64_t>byte << (8 * k)
            k += 1
    return value


# Fast decode for a little-endian HOST: load the width-sized integer with
# memcpy (no alignment requirement) and byte-swap when the source declares
# big-endian order (`src_big`).
cdef inline uint64_t _decode_le_host(const char* p, Py_ssize_t width, int src_big) noexcept:
    cdef uint16_t v16
    cdef uint32_t v32
    cdef uint64_t v64
    if width == 1:
        return <uint64_t>(<const unsigned char*>p)[0]
    elif width == 2:
        memcpy(&v16, p, 2)
        return <uint64_t>(_bswap16(v16) if src_big else v16)
    elif width == 4:
        memcpy(&v32, p, 4)
        return <uint64_t>(_bswap32(v32) if src_big else v32)
    else:
        memcpy(&v64, p, 8)
        return _bswap64(v64) if src_big else v64


# LSD radix sort (256 buckets per pass) for fixed-width unsigned integers.
# `tmp` must have room for n elements.  On return the sorted data lives in
# `data` (an even number of passes swaps source/destination back).
cdef void _radix_sort_u32(uint32_t* data, Py_ssize_t n, uint32_t* tmp) noexcept:
    cdef size_t counts[256]
    cdef uint32_t* src = data
    cdef uint32_t* dst = tmp
    cdef Py_ssize_t i
    cdef int shift = 0
    cdef int b
    cdef size_t pos, count
    while shift < 32:
        memset(counts, 0, sizeof(counts))
        i = 0
        while i < n:
            counts[(src[i] >> shift) & 0xFF] += 1
            i += 1
        pos = 0
        b = 0
        while b < 256:
            count = counts[b]
            counts[b] = pos
            pos += count
            b += 1
        i = 0
        while i < n:
            b = (src[i] >> shift) & 0xFF
            dst[counts[b]] = src[i]
            counts[b] += 1
            i += 1
        src, dst = dst, src
        shift += 8


cdef void _radix_sort_u64(uint64_t* data, Py_ssize_t n, uint64_t* tmp) noexcept:
    cdef size_t counts[256]
    cdef uint64_t* src = data
    cdef uint64_t* dst = tmp
    cdef Py_ssize_t i
    cdef int shift = 0
    cdef int b
    cdef size_t pos, count
    while shift < 64:
        memset(counts, 0, sizeof(counts))
        i = 0
        while i < n:
            counts[(src[i] >> shift) & 0xFF] += 1
            i += 1
        pos = 0
        b = 0
        while b < 256:
            count = counts[b]
            counts[b] = pos
            pos += count
            b += 1
        i = 0
        while i < n:
            b = (src[i] >> shift) & 0xFF
            dst[counts[b]] = src[i]
            counts[b] += 1
            i += 1
        src, dst = dst, src
        shift += 8


# Parse a PEP 3118 format string of the form [endian][typecode], where the
# typecode is a plain integer/bool scalar.  Returns 1 and fills `fmt` when
# the buffer is an integer buffer this fast path understands.
cdef int _parse_integer_format(const char* fmt, Py_ssize_t itemsize,
                               int host_big, BufferFormat* bf) noexcept:
    cdef const char* p = fmt
    cdef char tc
    cdef int order = 0  # 0: native ('@', '=', or absent), 1: little '<', 2: big '>'/'!'

    bf.supported = 0
    bf.is_signed = 0
    bf.src_big = host_big
    bf.width = itemsize

    if p == NULL:
        return 0
    if p[0] == '@' or p[0] == '=':
        order = 0
        p += 1
    elif p[0] == '<':
        order = 1
        p += 1
    elif p[0] == '>' or p[0] == '!':
        order = 2
        p += 1

    # Only a single scalar typecode is accepted (rejects counted and
    # structured formats such as "3I" or "(2)i").
    if p[0] == '\0' or p[1] != '\0':
        return 0

    tc = p[0]
    if tc == '?' or tc == 'B':          # bool / unsigned char
        bf.is_signed = 0
    elif tc == 'b':                    # signed char
        bf.is_signed = 1
    elif tc == 'H':                    # unsigned short
        bf.is_signed = 0
    elif tc == 'h':                    # signed short
        bf.is_signed = 1
    elif tc == 'I':                    # unsigned int
        bf.is_signed = 0
    elif tc == 'i':                    # signed int
        bf.is_signed = 1
    elif tc == 'L':                    # unsigned long
        bf.is_signed = 0
    elif tc == 'l':                    # signed long
        bf.is_signed = 1
    elif tc == 'Q':                    # unsigned long long
        bf.is_signed = 0
    elif tc == 'q':                    # signed long long
        bf.is_signed = 1
    elif tc == 'N':                    # size_t
        bf.is_signed = 0
    elif tc == 'n':                    # ssize_t
        bf.is_signed = 1
    else:
        # Floating point ('f', 'd', 'e', ...), unicode ('u'), complex, ...
        return 0

    if itemsize != 1 and itemsize != 2 and itemsize != 4 and itemsize != 8:
        return 0

    if order == 1:
        bf.src_big = 0
    elif order == 2:
        bf.src_big = 1
    else:
        bf.src_big = host_big

    bf.supported = 1
    return 1


# Common buffer acquisition/validation used by the width-specific extracts.
# On success `view` is filled and must be released with PyBuffer_Release.
# Returns 0 on success, 1 when the object is not a one-dimensional plain
# integer buffer (caller should use the legacy iterable path).
cdef int _acquire_integer_buffer(object values, Py_buffer* view, BufferFormat* bf) except -1:
    cdef int host_big = 1 if not _host_is_little_endian() else 0
    if not PyObject_CheckBuffer(values):
        return 1
    PyObject_GetBuffer(values, view, PyBUF_FORMAT | PyBUF_STRIDES)
    if view.ndim != 1:
        PyBuffer_Release(view)
        return 1
    if not _parse_integer_format(view.format, view.itemsize, host_big, bf) or not bf.supported:
        PyBuffer_Release(view)
        return 1
    return 0


cdef int _extract_sorted_u32(object values, uint32_t** out_arr,
                            Py_ssize_t* out_n) except -1:
    """
    Decode `values` into a malloc'd, sorted array of uint32_t.

    Returns 0 on success (the caller owns *out_arr and must free it) and
    sets *out_n to the number of elements (0 for an empty buffer).
    Returns 1 when `values` is not a supported integer buffer, in which
    case the caller should fall back to the generic iterable path.
    Raises OverflowError with the same messages as a list conversion when an
    element is negative or does not fit in uint32_t.
    """
    cdef Py_buffer view
    cdef BufferFormat bf
    cdef int host_big = 1 if not _host_is_little_endian() else 0
    cdef Py_ssize_t n, i, stride
    cdef const char* base
    cdef uint32_t* data = NULL
    cdef uint32_t* tmp = NULL
    cdef uint64_t decoded, sign_bit
    cdef int sorted = 1
    cdef int bulk_native = 0

    out_arr[0] = NULL
    out_n[0] = 0

    if _acquire_integer_buffer(values, &view, &bf) == 1:
        return 1

    try:
        n = view.shape[0]
        if n == 0:
            return 0
        stride = view.strides[0] if view.strides != NULL else view.itemsize
        base = <const char*>view.buf

        data = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
        if data == NULL:
            raise MemoryError()

        # Hottest case: contiguous 32-bit elements in host byte order
        # (array('I'), native numpy uint32, native memoryview, ...).
        bulk_native = (not host_big and bf.width == 4 and stride == 4
                       and bf.src_big == 0)
        if bulk_native:
            memcpy(data, base, <size_t>n * 4)
            if bf.is_signed:
                i = 0
                while i < n:
                    if data[i] & 0x80000000u:
                        raise OverflowError("can't convert negative value to uint32_t")
                    if i > 0 and data[i] < data[i - 1]:
                        sorted = 0
                    i += 1
            else:
                i = 1
                while i < n:
                    if data[i] < data[i - 1]:
                        sorted = 0
                        break
                    i += 1
        else:
            sign_bit = <uint64_t>1 << (8 * bf.width - 1)
            i = 0
            while i < n:
                if host_big:
                    decoded = _decode_integer(base + i * stride, bf.width, bf.src_big)
                else:
                    decoded = _decode_le_host(base + i * stride, bf.width, bf.src_big)
                if bf.is_signed and (decoded & sign_bit):
                    raise OverflowError("can't convert negative value to uint32_t")
                if decoded > 0xFFFFFFFFu:
                    raise OverflowError("value too large to convert to uint32_t")
                data[i] = <uint32_t>decoded
                if i > 0 and data[i] < data[i - 1]:
                    sorted = 0
                i += 1

        if not sorted:
            tmp = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
            if tmp == NULL:
                raise MemoryError()
            _radix_sort_u32(data, n, tmp)
            free(tmp)
            tmp = NULL

        out_arr[0] = data
        out_n[0] = n
        data = NULL  # ownership transferred to the caller
        return 0
    finally:
        if data != NULL:
            free(data)
        if tmp != NULL:
            free(tmp)
        PyBuffer_Release(&view)


cdef int _extract_sorted_u64(object values, uint64_t** out_arr,
                            Py_ssize_t* out_n) except -1:
    """
    Decode `values` into a malloc'd, sorted array of uint64_t.

    Same contract as `_extract_sorted_u32`; negative elements raise
    OverflowError (matching `vector[uint64_t]` conversion of a list).
    When every value fits in 32 bits the cheaper 32-bit radix sort is
    used before widening back to uint64.
    """
    cdef Py_buffer view
    cdef BufferFormat bf
    cdef int host_big = 1 if not _host_is_little_endian() else 0
    cdef Py_ssize_t n, i, stride
    cdef const char* base
    cdef uint64_t* data = NULL
    cdef uint64_t* tmp = NULL
    cdef uint32_t* narrow = NULL
    cdef uint32_t* tmp32 = NULL
    cdef uint64_t decoded, sign_bit
    cdef int sorted = 1
    cdef int all_u32 = 1
    cdef int bulk_native = 0

    out_arr[0] = NULL
    out_n[0] = 0

    if _acquire_integer_buffer(values, &view, &bf) == 1:
        return 1

    try:
        n = view.shape[0]
        if n == 0:
            return 0
        stride = view.strides[0] if view.strides != NULL else view.itemsize
        base = <const char*>view.buf

        data = <uint64_t*>malloc(<size_t>n * sizeof(uint64_t))
        if data == NULL:
            raise MemoryError()

        # Hottest case: contiguous 64-bit elements in host byte order
        # (array('Q'), native numpy uint64, native memoryview, ...).
        bulk_native = (not host_big and bf.width == 8 and stride == 8
                       and bf.src_big == 0)
        if bulk_native:
            memcpy(data, base, <size_t>n * 8)
            if bf.is_signed:
                i = 0
                while i < n:
                    if data[i] & 0x8000000000000000ULL:
                        raise OverflowError("can't convert negative value to uint64_t")
                    if data[i] > 0xFFFFFFFFu:
                        all_u32 = 0
                    if i > 0 and data[i] < data[i - 1]:
                        sorted = 0
                    i += 1
            else:
                i = 0
                while i < n:
                    if data[i] > 0xFFFFFFFFu:
                        all_u32 = 0
                    if i > 0 and data[i] < data[i - 1]:
                        sorted = 0
                    i += 1
        else:
            sign_bit = <uint64_t>1 << (8 * bf.width - 1)
            i = 0
            while i < n:
                if host_big:
                    decoded = _decode_integer(base + i * stride, bf.width, bf.src_big)
                else:
                    decoded = _decode_le_host(base + i * stride, bf.width, bf.src_big)
                if bf.is_signed and (decoded & sign_bit):
                    raise OverflowError("can't convert negative value to uint64_t")
                data[i] = decoded
                if decoded > 0xFFFFFFFFu:
                    all_u32 = 0
                if i > 0 and data[i] < data[i - 1]:
                    sorted = 0
                i += 1

        if not sorted:
            if all_u32:
                # Sort the low 32 bits with the faster 32-bit radix, then
                # widen the sorted result back into the uint64 array.
                narrow = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
                tmp32 = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
                if narrow == NULL or tmp32 == NULL:
                    raise MemoryError()
                i = 0
                while i < n:
                    narrow[i] = <uint32_t>data[i]
                    i += 1
                _radix_sort_u32(narrow, n, tmp32)
                i = 0
                while i < n:
                    data[i] = <uint64_t>narrow[i]
                    i += 1
                free(narrow)
                free(tmp32)
                narrow = NULL
                tmp32 = NULL
            else:
                tmp = <uint64_t*>malloc(<size_t>n * sizeof(uint64_t))
                if tmp == NULL:
                    raise MemoryError()
                _radix_sort_u64(data, n, tmp)
                free(tmp)
                tmp = NULL

        out_arr[0] = data
        out_n[0] = n
        data = NULL  # ownership transferred to the caller
        return 0
    finally:
        if data != NULL:
            free(data)
        if tmp != NULL:
            free(tmp)
        if narrow != NULL:
            free(narrow)
        if tmp32 != NULL:
            free(tmp32)
        PyBuffer_Release(&view)
