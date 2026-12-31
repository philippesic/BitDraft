#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdio>

extern "C" void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) noexcept {
    if (fd >= 0 && length > (10ULL << 30) && prot == PROT_READ && (flags & MAP_POPULATE)) {
        std::fprintf(stderr, "demand paging read-only target, bytes=%zu\n", length);
        flags &= ~MAP_POPULATE;
    }
    return reinterpret_cast<void *>(syscall(SYS_mmap, addr, length, prot, flags, fd, offset));
}
