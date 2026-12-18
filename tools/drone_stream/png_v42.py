"""Optional per-thread libdeflate encoder for the same indexed PNG scanlines."""
import ctypes as c
import threading
import weakref
import zlib


class Compressor:
    def __init__(self):
        lib = c.CDLL('libdeflate.so.0')
        alloc = lib.libdeflate_alloc_compressor
        alloc.argtypes,alloc.restype = [c.c_int],c.c_void_p
        free = lib.libdeflate_free_compressor
        free.argtypes,free.restype = [c.c_void_p],None
        self.encode = lib.libdeflate_zlib_compress
        self.encode.argtypes = [c.c_void_p,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t]
        self.encode.restype = c.c_size_t
        self.buffer = c.create_string_buffer(42000)
        self.encoder = alloc(1)
        if not self.encoder:
            raise MemoryError('Cannot allocate PNG encoder')
        weakref.finalize(self,free,self.encoder)

    def __call__(self,rows):
        n = self.encode(self.encoder,rows.ctypes.data,rows.nbytes,self.buffer,len(self.buffer))
        return self.buffer[:n] if n else zlib.compress(rows,1)


_local = threading.local()


def encode(rows):
    if not hasattr(_local,'codec'):
        try:
            _local.codec = Compressor()
        except (OSError,AttributeError,MemoryError):
            _local.codec = lambda buf:zlib.compress(buf,1)
    if not rows.flags.c_contiguous or rows.dtype.name!='uint8':
        raise ValueError('Expected contiguous PNG scanlines')
    return _local.codec(rows)
