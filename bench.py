import torch, ctypes

sideaware_alloc = torch.cuda.memory.CUDAPluggableAllocator('./sideaware.so', 'sideaware_malloc_auto', 'sideaware_free_auto')
torch.cuda.memory.change_current_allocator(sideaware_alloc)
lib = ctypes.CDLL('./sideaware.so')

lib.sideaware_memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
lib.sideaware_memcpy.restype = None
lib.sideaware_sm_side_summary.argtypes = []
lib.sideaware_sm_side_summary.restype = ctypes.POINTER(ctypes.c_int * 5)

info = tuple(lib.sideaware_sm_side_summary().contents)
print(f'SMs: {info[0]}  side0: {info[1]}  side1: {info[2]}  min: {info[3]}  hash: {hex(info[4])}')

def bench(size_mb, dtype=torch.float32, iters=20, warmup=5):
    elem_size = torch.empty(1, dtype=dtype).element_size()
    n = int(size_mb * 1e6 / elem_size)
    # Round down to vector alignment (32 bytes)
    n = (n * elem_size // 32) * 32 // elem_size
    if n == 0:
        return

    src = torch.randn(n, device='cuda', dtype=dtype) if dtype.is_floating_point else torch.randint(0, 127, (n,), device='cuda', dtype=dtype)
    dst = torch.empty_like(src)

    stream = torch.cuda.current_stream()
    src_ptr, dst_ptr = src.data_ptr(), dst.data_ptr()
    nbytes = n * elem_size

    # warmup
    for _ in range(warmup):
        lib.sideaware_memcpy(dst_ptr, src_ptr, nbytes, stream)
        dst.copy_(src)
    torch.cuda.synchronize()

    # bench sideaware
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        lib.sideaware_memcpy(dst_ptr, src_ptr, nbytes, stream)
    e.record()
    torch.cuda.synchronize()
    sa_ms = s.elapsed_time(e) / iters

    # bench pytorch
    s.record()
    for _ in range(iters):
        dst.copy_(src)
    e.record()
    torch.cuda.synchronize()
    pt_ms = s.elapsed_time(e) / iters

    sa_bw = 2 * nbytes / sa_ms / 1e6  # GB/s (read+write)
    pt_bw = 2 * nbytes / pt_ms / 1e6
    ratio = pt_ms / sa_ms

    print(f'  {size_mb:>8.0f} MB  |  {sa_ms:7.3f} ms  {sa_bw:7.1f} GB/s  |  {pt_ms:7.3f} ms  {pt_bw:7.1f} GB/s  |  {ratio:.3f}x')

    # verify correctness
    assert torch.equal(dst, src), f"MISMATCH at {size_mb} MB!"

    del src, dst
    torch.cuda.empty_cache()

print()
print(f'{"Size":>10}  |  {"Sideaware memcpy":^24}  |  {"PyTorch .copy_()":^24}  |  Speedup')
print('-' * 90)
for mb in [1, 4, 16, 64, 256, 512, 1024, 2048, 4096, 8192, 16000]:
    try:
        bench(mb)
    except RuntimeError as ex:
        print(f'  {mb:>8.0f} MB  |  skipped: {ex}')
