#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "physfs_async_save_spool.h"
#include "physfs_vfs_cache.h"
#include "hook_util.h"
#include "os_tune.h"
#include "x64_len_dec.h"

#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace ckit::save {

namespace {

static_assert(sizeof(SRWLOCK) == sizeof(void*), "SRWLOCK must be pointer-sized");

using FnPhysfsOpenWrite   = void*(__fastcall*)(const char* fname);
using FnPhysfsDoOpenWrite = void*(__fastcall*)(const char* fname, int appending);
using FnPhysfsWriteBytes  = int64_t(__fastcall*)(void* file, const void* buf, uint64_t len);
using FnPhysfsWrite       = int64_t(__fastcall*)(void* file, const void* buf, uint32_t obj_sz, uint32_t obj_cnt);
using FnPhysfsFlush       = int(__fastcall*)(void* file);
using FnPhysfsSetBuffer   = int(__fastcall*)(void* file, uint64_t bufsize);
using FnPhysfsEof         = int(__fastcall*)(void* file);
using FnPhysfsReadBytes   = int64_t(__fastcall*)(void* file, void* buf, uint64_t len);
using FnPhysfsRead        = int64_t(__fastcall*)(void* file, void* buf, uint32_t obj_sz, uint32_t obj_cnt);
using FnPhysfsTell        = int64_t(__fastcall*)(void* file);
using FnPhysfsSeek        = int(__fastcall*)(void* file, uint64_t pos);
using FnPhysfsFileLength  = int64_t(__fastcall*)(void* file);
using FnPhysfsClose       = int(__fastcall*)(void* file);
using FnPhysfsGetWriteDir = const char*(__fastcall*)();
using FnPhysfsOpenRead    = void*(__fastcall*)(const char* fname);
using FnPhysfsOpenAppend  = void*(__fastcall*)(const char* fname);
using FnPhysfsDelete      = int(__fastcall*)(const char* fname);
using FnPhysfsStat        = int(__fastcall*)(const char* fname, void* st);
using FnPhysfsExists      = int(__fastcall*)(const char* fname);
using FnPhysfsGetRealDir  = const char*(__fastcall*)(const char* fname);
using FnPhysfsFindDir     = void*(__fastcall*)(const char* fname);
using FnPhysfsEnumerate   = int(__fastcall*)(const char* dir, void* cb, void* data);
using FnPhysfsEnumFiles   = char**(__fastcall*)(const char* dir);
using FnPhysfsDeinit      = int(__fastcall*)();
using FnMoveFileExW       = BOOL(WINAPI*)(LPCWSTR, LPCWSTR, DWORD);
using FnDeleteFileW       = BOOL(WINAPI*)(LPCWSTR);

std::atomic<PhysfsAsyncSaveSpool*> g_active_instance{nullptr};
std::atomic<uint32_t>              g_active_detour_readers{0u};

struct DetourReaderGuard {
    PhysfsAsyncSaveSpool* inst = nullptr;

    DetourReaderGuard() noexcept {
        g_active_detour_readers.fetch_add(1u, std::memory_order_seq_cst);
        inst = g_active_instance.load(std::memory_order_seq_cst);
    }

    ~DetourReaderGuard() noexcept {
        g_active_detour_readers.fetch_sub(1u, std::memory_order_release);
    }

    DetourReaderGuard(const DetourReaderGuard&) = delete;
    DetourReaderGuard& operator=(const DetourReaderGuard&) = delete;
};

struct ScopedSrwShared {
    SRWLOCK* lock;
    explicit ScopedSrwShared(SRWLOCK* l) noexcept : lock(l) { AcquireSRWLockShared(lock); }
    ~ScopedSrwShared() noexcept { ReleaseSRWLockShared(lock); }
    ScopedSrwShared(const ScopedSrwShared&) = delete;
    ScopedSrwShared& operator=(const ScopedSrwShared&) = delete;
};

struct ScopedSrwExclusive {
    SRWLOCK* lock;
    explicit ScopedSrwExclusive(SRWLOCK* l) noexcept : lock(l) { AcquireSRWLockExclusive(lock); }
    ~ScopedSrwExclusive() noexcept { ReleaseSRWLockExclusive(lock); }
    ScopedSrwExclusive(const ScopedSrwExclusive&) = delete;
    ScopedSrwExclusive& operator=(const ScopedSrwExclusive&) = delete;
};

FnPhysfsOpenWrite          g_orig_open_write    = nullptr;
FnPhysfsDoOpenWrite        g_orig_do_open_write = nullptr;
FnPhysfsWriteBytes         g_orig_write_bytes   = nullptr;
FnPhysfsWrite              g_orig_write         = nullptr;
FnPhysfsFlush              g_orig_flush         = nullptr;
FnPhysfsSetBuffer          g_orig_set_buffer    = nullptr;
FnPhysfsEof                g_orig_eof           = nullptr;
FnPhysfsReadBytes          g_orig_read_bytes    = nullptr;
FnPhysfsRead               g_orig_read          = nullptr;
FnPhysfsTell               g_orig_tell          = nullptr;
FnPhysfsSeek               g_orig_seek          = nullptr;
FnPhysfsFileLength         g_orig_file_length   = nullptr;
FnPhysfsClose              g_orig_close         = nullptr;
FnPhysfsGetWriteDir        g_get_write_dir      = nullptr;
FnPhysfsOpenRead           g_orig_open_read     = nullptr;
FnPhysfsOpenAppend         g_orig_open_append   = nullptr;
FnPhysfsDelete             g_orig_delete        = nullptr;
FnPhysfsStat               g_orig_stat          = nullptr;
FnPhysfsExists             g_orig_exists        = nullptr;
FnPhysfsGetRealDir         g_orig_get_real_dir  = nullptr;
FnPhysfsFindDir            g_orig_find_dir      = nullptr;
FnPhysfsEnumerate          g_orig_enumerate     = nullptr;
FnPhysfsEnumFiles          g_orig_enum_files    = nullptr;
FnPhysfsDeinit             g_orig_deinit        = nullptr;
std::atomic<FnMoveFileExW> g_orig_move_file_ex_w{nullptr};
std::atomic<FnDeleteFileW> g_orig_delete_file_w{nullptr};

inline char ToLowerAscii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

bool Utf8ToWide(const char* src, std::wstring& out) {
    out.clear();
    if (!src || !src[0]) return false;
    const int n = MultiByteToWideChar(CP_UTF8, 0, src, -1, nullptr, 0);
    if (n <= 1) return false;
    out.resize(static_cast<size_t>(n - 1));
    return MultiByteToWideChar(CP_UTF8, 0, src, -1, out.data(), n) == n;
}

std::atomic<uint64_t> g_sync_fallback_seq{0u};

void EnsureParentDirExistsW(const std::wstring& file_path) {
    const size_t last_slash = file_path.rfind(L'\\');
    if (last_slash == std::wstring::npos || last_slash <= 2u) return;
    size_t pos = 0u;
    if (file_path.size() >= 3u && file_path[1] == L':' && file_path[2] == L'\\') {
        pos = 3u;
    } else if (file_path.size() >= 2u && file_path[0] == L'\\' && file_path[1] == L'\\') {
        pos = file_path.find(L'\\', 2u);
        if (pos == std::wstring::npos) return;
        pos = file_path.find(L'\\', pos + 1u);
        if (pos == std::wstring::npos) return;
        ++pos;
    }
    while (pos <= last_slash) {
        const size_t next = file_path.find(L'\\', pos);
        if (next == std::wstring::npos || next > last_slash) break;
        if (next > 2u) {
            std::wstring dir = file_path.substr(0u, next);
            CreateDirectoryW(dir.c_str(), nullptr);
        }
        pos = next + 1u;
    }
}

bool WriteAtomicDirectW(const std::wstring& target_path, const uint8_t* data, size_t len) noexcept {
    if (target_path.empty() || (len > 0u && !data)) return false;
    try {
        EnsureParentDirExistsW(target_path);
        const uint64_t seq = g_sync_fallback_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
        const std::wstring tmp_path =
            target_path + L"." + std::to_wstring(GetCurrentProcessId()) + L"." +
            std::to_wstring(seq) + L".tmp_sync";
        HANDLE hf = CreateFileW(
            tmp_path.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return false;

        constexpr DWORD kChunkBytes = 64u * 1024u * 1024u;
        size_t off = 0u;
        bool write_ok = true;
        while (off < len) {
            const size_t rem = len - off;
            const DWORD to_write = (rem > kChunkBytes) ? kChunkBytes : static_cast<DWORD>(rem);
            DWORD written = 0u;
            if (!WriteFile(hf, data + off, to_write, &written, nullptr) || written == 0u) {
                write_ok = false;
                break;
            }
            off += static_cast<size_t>(written);
        }
        if (write_ok) {
            FlushFileBuffers(hf);
        }
        CloseHandle(hf);
        if (!write_ok) {
            DeleteFileW(tmp_path.c_str());
            return false;
        }
        if (!MoveFileExW(tmp_path.c_str(), target_path.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            DeleteFileW(tmp_path.c_str());
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

void* ResolveHostExportByNameOrPrefix(uintptr_t host_base,
                                      const char* plain,
                                      const char* mangled_prefix) noexcept {
    if (!host_base) return nullptr;
    __try {
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(host_base);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0) return nullptr;
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
            host_base + static_cast<size_t>(dos->e_lfanew));
        if (nt->Signature != IMAGE_NT_SIGNATURE ||
            nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
            return nullptr;
        }
        const uint32_t img_sz = nt->OptionalHeader.SizeOfImage;
        const auto& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
        if (!dd.VirtualAddress || dd.Size < sizeof(IMAGE_EXPORT_DIRECTORY) ||
            dd.VirtualAddress >= img_sz) {
            return nullptr;
        }
        const auto* exp   = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(host_base + dd.VirtualAddress);
        const auto* names = reinterpret_cast<const uint32_t*>(host_base + exp->AddressOfNames);
        const auto* ords  = reinterpret_cast<const uint16_t*>(host_base + exp->AddressOfNameOrdinals);
        const auto* funcs = reinterpret_cast<const uint32_t*>(host_base + exp->AddressOfFunctions);
        const size_t mlen = mangled_prefix ? std::strlen(mangled_prefix) : 0u;
        void* found = nullptr;
        uint32_t matches = 0u;
        for (uint32_t i = 0u; i < exp->NumberOfNames; ++i) {
            const uint32_t nrva = names[i];
            if (!nrva || nrva >= img_sz) continue;
            const char* sym = reinterpret_cast<const char*>(host_base + nrva);
            const bool eq = (plain && std::strcmp(sym, plain) == 0) ||
                            (mangled_prefix && std::strncmp(sym, mangled_prefix, mlen) == 0);
            if (!eq) continue;
            ++matches;
            if (matches > 1u) return nullptr;
            const uint16_t ord = ords[i];
            if (ord >= exp->NumberOfFunctions) return nullptr;
            const uint32_t frva = funcs[ord];
            if (!frva || frva >= img_sz) return nullptr;
            found = reinterpret_cast<void*>(host_base + frva);
        }
        return (matches == 1u) ? found : nullptr;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

void* DecodeTailJmpDoOpenWrite(void* open_write_fn) noexcept {
    if (!open_write_fn) return nullptr;
    __try {
        const auto* c = reinterpret_cast<const uint8_t*>(open_write_fn);
        if (c[0] == 0x33u && c[1] == 0xD2u && c[2] == 0xE9u) {
            int32_t rel = 0;
            std::memcpy(&rel, c + 3, 4u);
            return const_cast<uint8_t*>(c + 7 + rel);
        }
        return nullptr;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

void* DecodeSubRsp28CallHelper(void* fn) noexcept {
    if (!fn) return nullptr;
    __try {
        const auto* c = reinterpret_cast<const uint8_t*>(fn);
        if (c[0] == 0x48u && c[1] == 0x83u && c[2] == 0xECu && c[3] == 0x28u && c[4] == 0xE8u) {
            int32_t rel = 0;
            std::memcpy(&rel, c + 5, 4u);
            return const_cast<uint8_t*>(c + 9 + rel);
        }
        return nullptr;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

template <typename FnT>
bool HookPhysfsExport(const char* name, void* target, void* detour, FnT& out_orig) {
    static_assert(sizeof(FnT) == sizeof(void*), "Function pointer must match void* size");
    if (!target || !detour) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(target);
    uint8_t bytes[32]{};
    if (!eng::patch::SafeReadBytes(addr, bytes, sizeof(bytes))) return false;

    const size_t near_len = sig_x64::AutoComputeNearLen(bytes, sizeof(bytes), 5u);
    if (near_len >= 5u && near_len <= 24u) {
        const size_t abs_len = sig_x64::AutoComputeNearLen(bytes, sizeof(bytes), 14u);
        if (eng::patch::InstallInlineAuto(name, addr, near_len, abs_len,
                                          detour, reinterpret_cast<void**>(&out_orig)) &&
            out_orig != nullptr) {
            return true;
        }
        out_orig = nullptr;
        return false;
    }

    const size_t reloc_len = sig_x64::AutoComputeRelocatableLen(bytes, sizeof(bytes), 5u);
    if (reloc_len < 5u || reloc_len > 24u) return false;

    size_t off = 0u;
    sig_x64::InsnInfo last_ins{};
    while (off < reloc_len) {
        last_ins = sig_x64::DecodeInsn(bytes + off, reloc_len - off);
        if (last_ins.len == 0u || off + last_ins.len > reloc_len) return false;
        off += last_ins.len;
    }
    const size_t verified_fn_size = last_ins.is_direct_jmp_rel32 ? reloc_len : 0u;

    if (!eng::patch::InstallInlineVerified(name, addr, verified_fn_size, true,
                                           detour, reinterpret_cast<void**>(&out_orig)) ||
        out_orig == nullptr) {
        out_orig = nullptr;
        return false;
    }
    return true;
}

void MaybeBarrierAscii(const char* fname) noexcept {
    DetourReaderGuard guard;
    if (guard.inst && guard.inst->HasPendingCommits() && guard.inst->ShouldBarrierPath(fname)) {
        guard.inst->FlushBarrier();
    }
}

void MaybeBarrierWide(LPCWSTR wpath) noexcept {
    DetourReaderGuard guard;
    if (guard.inst && guard.inst->HasPendingCommits() && guard.inst->ShouldBarrierWidePath(wpath)) {
        guard.inst->FlushBarrier();
    }
}

void StaticVfsSaveBarrier() noexcept {
    DetourReaderGuard guard;
    if (guard.inst && guard.inst->HasPendingCommits()) {
        guard.inst->FlushBarrier();
    }
}

void* TryOpenSpoolCommon(const char* fname) {
    DetourReaderGuard guard;
    PhysfsAsyncSaveSpool* inst = guard.inst;
    if (!inst || !inst->IsActive() || !fname || !g_get_write_dir) return nullptr;
    if (inst->IsBypassActive()) return nullptr;
    if (!inst->ShouldSpoolPath(fname)) return nullptr;

    const char* wdir = g_get_write_dir();
    if (!wdir || !wdir[0]) return nullptr;

    if (inst->FlushBeforeOpenWrite() && inst->HasPendingCommits()) {
        inst->FlushBarrier();
    }
    return inst->OpenSpoolHandle(wdir, fname);
}

void* __fastcall DetourPhysfsOpenWrite(const char* fname) {
    if (void* h = TryOpenSpoolCommon(fname)) {
        return h;
    }
    MaybeBarrierAscii(fname);
    return g_orig_open_write(fname);
}

void* __fastcall DetourPhysfsDoOpenWrite(const char* fname, int appending) {
    if (appending == 0) {
        if (void* h = TryOpenSpoolCommon(fname)) {
            return h;
        }
    }
    MaybeBarrierAscii(fname);
    return g_orig_do_open_write(fname, appending);
}

int64_t __fastcall DetourPhysfsWriteBytes(void* file, const void* buf, uint64_t len) {
    int64_t ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TryWriteBytes(file, buf, len, ret)) {
            return ret;
        }
    }
    return g_orig_write_bytes(file, buf, len);
}

int64_t __fastcall DetourPhysfsWrite(void* file, const void* buf, uint32_t obj_sz, uint32_t obj_cnt) {
    int64_t ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TryWriteObjects(file, buf, obj_sz, obj_cnt, ret)) {
            return ret;
        }
    }
    return g_orig_write(file, buf, obj_sz, obj_cnt);
}

int __fastcall DetourPhysfsFlush(void* file) {
    int ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TryFlushHandle(file, ret)) {
            return ret;
        }
    }
    return g_orig_flush(file);
}

int __fastcall DetourPhysfsSetBuffer(void* file, uint64_t bufsize) {
    int ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TrySetBufferHandle(file, bufsize, ret)) {
            return ret;
        }
    }
    return g_orig_set_buffer(file, bufsize);
}

int __fastcall DetourPhysfsEof(void* file) {
    int ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TryEofHandle(file, ret)) {
            return ret;
        }
    }
    return g_orig_eof(file);
}

int64_t __fastcall DetourPhysfsReadBytes(void* file, void* buf, uint64_t len) {
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->IsSpoolHandle(file)) {
            return -1;
        }
    }
    return g_orig_read_bytes(file, buf, len);
}

int64_t __fastcall DetourPhysfsRead(void* file, void* buf, uint32_t obj_sz, uint32_t obj_cnt) {
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->IsSpoolHandle(file)) {
            return -1;
        }
    }
    return g_orig_read(file, buf, obj_sz, obj_cnt);
}

int64_t __fastcall DetourPhysfsTell(void* file) {
    int64_t ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TryTellHandle(file, ret)) {
            return ret;
        }
    }
    return g_orig_tell(file);
}

int __fastcall DetourPhysfsSeek(void* file, uint64_t pos) {
    int ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TrySeekHandle(file, pos, ret)) {
            return ret;
        }
    }
    return g_orig_seek(file, pos);
}

int64_t __fastcall DetourPhysfsFileLength(void* file) {
    int64_t ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TryFileLengthHandle(file, ret)) {
            return ret;
        }
    }
    return g_orig_file_length(file);
}

int __fastcall DetourPhysfsClose(void* file) {
    int ret = 0;
    {
        DetourReaderGuard guard;
        if (guard.inst && guard.inst->TryCloseSpoolHandle(file, ret)) {
            return ret;
        }
    }
    return g_orig_close(file);
}

void* __fastcall DetourPhysfsOpenRead(const char* fname) {
    MaybeBarrierAscii(fname);
    return g_orig_open_read(fname);
}

void* __fastcall DetourPhysfsOpenAppend(const char* fname) {
    MaybeBarrierAscii(fname);
    return g_orig_open_append(fname);
}

int __fastcall DetourPhysfsDelete(const char* fname) {
    MaybeBarrierAscii(fname);
    return g_orig_delete(fname);
}

int __fastcall DetourPhysfsStat(const char* fname, void* st) {
    MaybeBarrierAscii(fname);
    return g_orig_stat(fname, st);
}

int __fastcall DetourPhysfsExists(const char* fname) {
    MaybeBarrierAscii(fname);
    return g_orig_exists(fname);
}

const char* __fastcall DetourPhysfsGetRealDir(const char* fname) {
    MaybeBarrierAscii(fname);
    return g_orig_get_real_dir(fname);
}

void* __fastcall DetourPhysfsFindDir(const char* fname) {
    MaybeBarrierAscii(fname);
    return g_orig_find_dir(fname);
}

int __fastcall DetourPhysfsEnumerate(const char* dir, void* cb, void* data) {
    MaybeBarrierAscii(dir);
    return g_orig_enumerate(dir, cb, data);
}

char** __fastcall DetourPhysfsEnumFiles(const char* dir) {
    MaybeBarrierAscii(dir);
    return g_orig_enum_files(dir);
}

int __fastcall DetourPhysfsDeinit() {
    {
        DetourReaderGuard guard;
        if (guard.inst) {
            guard.inst->FlushBarrier();
        }
    }
    return g_orig_deinit ? g_orig_deinit() : 1;
}

BOOL WINAPI DetourMoveFileExW(LPCWSTR lpExisting, LPCWSTR lpNew, DWORD dwFlags) {
    MaybeBarrierWide(lpExisting);
    MaybeBarrierWide(lpNew);
    const FnMoveFileExW orig = g_orig_move_file_ex_w.load(std::memory_order_acquire);
    return orig ? orig(lpExisting, lpNew, dwFlags) : FALSE;
}

BOOL WINAPI DetourDeleteFileW(LPCWSTR lpFileName) {
    MaybeBarrierWide(lpFileName);
    const FnDeleteFileW orig = g_orig_delete_file_w.load(std::memory_order_acquire);
    return orig ? orig(lpFileName) : FALSE;
}

}

PhysfsAsyncSaveSpool::PhysfsAsyncSaveSpool(size_t max_queue_depth) noexcept
    : spool_(max_queue_depth > 0u ? max_queue_depth : 8u) {
    InitializeSRWLock(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
}

PhysfsAsyncSaveSpool::~PhysfsAsyncSaveSpool() {
    Shutdown(eng::os::IsDllShutdownInProgress());
}

void PhysfsAsyncSaveSpool::ConfigureLimits(size_t max_spool_bytes,
                                           size_t initial_reserve_bytes) noexcept {
    constexpr size_t kMaxSafeSpoolBytes = static_cast<size_t>(INT64_MAX);
    const size_t raw_max = (max_spool_bytes > 0u) ? max_spool_bytes : (512u * 1024u * 1024u);
    max_spool_bytes_       = (raw_max <= kMaxSafeSpoolBytes) ? raw_max : kMaxSafeSpoolBytes;
    initial_reserve_bytes_ = initial_reserve_bytes;
}

bool PhysfsAsyncSaveSpool::ContainsSaveGamesAscii(const char* s) noexcept {
    if (!s || !s[0]) return true;
    if ((s[0] == '/' || s[0] == '\\') && s[1] == '\0') return true;
    static constexpr char kNeedle[] = "save games";
    constexpr size_t kN = sizeof(kNeedle) - 1u;
    for (const char* p = s; *p; ++p) {
        size_t k = 0u;
        while (k < kN && p[k] && ToLowerAscii(p[k]) == kNeedle[k]) ++k;
        if (k == kN) return true;
    }
    return false;
}

bool PhysfsAsyncSaveSpool::ContainsSaveGamesWide(const wchar_t* s) noexcept {
    if (!s) return false;
    static constexpr char kNeedle[] = "save games";
    constexpr size_t kN = sizeof(kNeedle) - 1u;
    for (const wchar_t* p = s; *p; ++p) {
        size_t k = 0u;
        while (k < kN && p[k]) {
            wchar_t wc = p[k];
            if (wc >= L'A' && wc <= L'Z') wc = static_cast<wchar_t>(wc + 32);
            if (wc != static_cast<wchar_t>(kNeedle[k])) break;
            ++k;
        }
        if (k == kN) return true;
    }
    return false;
}

bool PhysfsAsyncSaveSpool::NormalizeUtf8SavePathW(const char* write_dir_utf8,
                                                  const char* rel_fname_utf8,
                                                  std::wstring& out_path) {
    out_path.clear();
    if (!write_dir_utf8 || !write_dir_utf8[0] || !rel_fname_utf8 || !rel_fname_utf8[0]) {
        return false;
    }
    size_t rlen = 0u;
    for (const char* p = rel_fname_utf8; *p; ++p) {
        if (*p == ':' || *p == '*' || *p == '?') return false;
        if (p[0] == '.' && p[1] == '.') {
            const bool left_sep = (p == rel_fname_utf8) || (p[-1] == '/' || p[-1] == '\\');
            const bool right_sep = (p[2] == '\0' || p[2] == '/' || p[2] == '\\');
            if (left_sep && right_sep) return false;
        }
        ++rlen;
        if (rlen > 1024u) return false;
    }

    std::wstring wdir, wrel;
    if (!Utf8ToWide(write_dir_utf8, wdir) || !Utf8ToWide(rel_fname_utf8, wrel)) {
        return false;
    }
    for (wchar_t& ch : wdir) {
        if (ch == L'/') ch = L'\\';
    }
    while (!wdir.empty() && wdir.back() == L'\\') {
        wdir.pop_back();
    }
    if (wdir.empty()) return false;

    size_t start = 0u;
    while (start < wrel.size() && (wrel[start] == L'/' || wrel[start] == L'\\')) {
        ++start;
    }
    if (start >= wrel.size()) return false;

    std::wstring norm_rel = wrel.substr(start);
    for (wchar_t& ch : norm_rel) {
        if (ch == L'/') ch = L'\\';
    }
    out_path = wdir + L'\\' + norm_rel;
    return !out_path.empty();
}

bool PhysfsAsyncSaveSpool::ShouldSpoolPath(const char* fname) const noexcept {
    return (should_spool_path_ != nullptr) && should_spool_path_(fname);
}

bool PhysfsAsyncSaveSpool::ShouldBarrierPath(const char* fname) const noexcept {
    if (should_barrier_path_) {
        return should_barrier_path_(fname);
    }
    return ContainsSaveGamesAscii(fname) ||
           (should_spool_path_ != nullptr && should_spool_path_(fname));
}

bool PhysfsAsyncSaveSpool::ShouldBarrierWidePath(const wchar_t* wpath) const noexcept {
    if (should_barrier_wide_path_) {
        return should_barrier_wide_path_(wpath);
    }
    return ContainsSaveGamesWide(wpath);
}

bool PhysfsAsyncSaveSpool::IsBypassActive() const noexcept {
    return (is_bypass_active_ != nullptr) && is_bypass_active_();
}

int64_t PhysfsAsyncSaveSpool::WriteBytesLocked(SpoolWriteHandle* h, const void* buf, uint64_t len) noexcept {
    if (len == 0u) return 0;
    if (!buf || h->overflowed) return -1;

    const uint64_t end_pos = h->pos + len;
    if (end_pos < h->pos || end_pos > static_cast<uint64_t>(max_spool_bytes_)) {
        h->overflowed = true;
        return -1;
    }
    try {
        if (end_pos > h->buf.size()) {
            h->buf.resize(static_cast<size_t>(end_pos));
        }
        std::memcpy(h->buf.data() + static_cast<size_t>(h->pos), buf, static_cast<size_t>(len));
        h->pos = end_pos;
        return static_cast<int64_t>(len);
    } catch (...) {
        h->overflowed = true;
        return -1;
    }
}

PhysfsAsyncSaveSpool::SpoolWriteHandle* PhysfsAsyncSaveSpool::TakeHandle(const void* handle) noexcept {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return nullptr;
    }
    SpoolWriteHandle* h = nullptr;
    ScopedSrwExclusive lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    auto it = handles_.find(handle);
    if (it != handles_.end()) {
        h = it->second;
        handles_.erase(it);
        active_handles_.fetch_sub(1u, std::memory_order_release);
    }
    return h;
}

void* PhysfsAsyncSaveSpool::OpenSpoolHandle(const char* write_dir_utf8, const char* rel_fname_utf8) {
    std::wstring full_target;
    if (!NormalizeUtf8SavePathW(write_dir_utf8, rel_fname_utf8, full_target)) {
        return nullptr;
    }
    EnsureParentDirExistsW(full_target);
    auto* h = new (std::nothrow) SpoolWriteHandle();
    if (!h) return nullptr;

    h->target_path = std::move(full_target);
    if (initial_reserve_bytes_ > 0u) {
        try {
            h->buf.reserve(initial_reserve_bytes_);
        } catch (...) {
            delete h;
            return nullptr;
        }
    }

    {
        ScopedSrwExclusive lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
        try {
            handles_.emplace(h, h);
        } catch (...) {
            delete h;
            return nullptr;
        }
        active_handles_.fetch_add(1u, std::memory_order_release);
    }
    return static_cast<void*>(h);
}

bool PhysfsAsyncSaveSpool::IsSpoolHandle(const void* handle) const noexcept {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwShared lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    return handles_.find(handle) != handles_.end();
}

bool PhysfsAsyncSaveSpool::IsActiveSpoolHandle(const void* handle) noexcept {
    if (!handle) return false;
    DetourReaderGuard guard;
    return guard.inst != nullptr && guard.inst->IsSpoolHandle(handle);
}

bool PhysfsAsyncSaveSpool::TryWriteBytes(void* handle, const void* buf, uint64_t len, int64_t& out_ret) {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwExclusive lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    auto it = handles_.find(handle);
    if (it == handles_.end()) return false;
    out_ret = WriteBytesLocked(it->second, buf, len);
    return true;
}

bool PhysfsAsyncSaveSpool::TryWriteObjects(void* handle, const void* buf, uint32_t obj_sz, uint32_t obj_cnt, int64_t& out_ret) {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwExclusive lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    auto it = handles_.find(handle);
    if (it == handles_.end()) return false;
    if (obj_sz == 0u || obj_cnt == 0u) {
        out_ret = 0;
        return true;
    }
    const uint64_t total   = static_cast<uint64_t>(obj_sz) * static_cast<uint64_t>(obj_cnt);
    const int64_t  written = WriteBytesLocked(it->second, buf, total);
    out_ret = (written == static_cast<int64_t>(total)) ? static_cast<int64_t>(obj_cnt) : -1;
    return true;
}

bool PhysfsAsyncSaveSpool::TryFlushHandle(void* handle, int& out_ret) noexcept {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwShared lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    if (handles_.find(handle) == handles_.end()) return false;
    out_ret = 1;
    return true;
}

bool PhysfsAsyncSaveSpool::TrySetBufferHandle(void* handle, uint64_t, int& out_ret) noexcept {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwShared lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    if (handles_.find(handle) == handles_.end()) return false;
    out_ret = 1;
    return true;
}

bool PhysfsAsyncSaveSpool::TryEofHandle(void* handle, int& out_ret) const noexcept {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwShared lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    auto it = handles_.find(handle);
    if (it == handles_.end()) return false;
    const SpoolWriteHandle* h = it->second;
    out_ret = (h->pos >= static_cast<uint64_t>(h->buf.size())) ? 1 : 0;
    return true;
}

bool PhysfsAsyncSaveSpool::TryTellHandle(void* handle, int64_t& out_ret) const noexcept {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwShared lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    auto it = handles_.find(handle);
    if (it == handles_.end()) return false;
    out_ret = static_cast<int64_t>(it->second->pos);
    return true;
}

bool PhysfsAsyncSaveSpool::TrySeekHandle(void* handle, uint64_t pos, int& out_ret) {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwExclusive lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    auto it = handles_.find(handle);
    if (it == handles_.end()) return false;
    SpoolWriteHandle* h = it->second;
    if (pos > static_cast<uint64_t>(max_spool_bytes_)) {
        out_ret = 0;
        return true;
    }
    try {
        if (pos > h->buf.size()) {
            h->buf.resize(static_cast<size_t>(pos), 0u);
        }
        h->pos  = pos;
        out_ret = 1;
    } catch (...) {
        out_ret = 0;
    }
    return true;
}

bool PhysfsAsyncSaveSpool::TryFileLengthHandle(void* handle, int64_t& out_ret) const noexcept {
    if (!handle || active_handles_.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    ScopedSrwShared lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
    auto it = handles_.find(handle);
    if (it == handles_.end()) return false;
    out_ret = static_cast<int64_t>(it->second->buf.size());
    return true;
}

bool PhysfsAsyncSaveSpool::TryCloseSpoolHandle(void* handle, int& out_ret) {
    SpoolWriteHandle* h = TakeHandle(handle);
    if (!h) return false;
    std::unique_ptr<SpoolWriteHandle> h_guard(h);

    bool ok = false;
    const uint64_t nbytes = static_cast<uint64_t>(h->buf.size());
    if (!h->overflowed) {
        struct SyncFallbackCtx {
            std::atomic<bool> armed{false};
            std::atomic<bool> in_submit{true};
            std::atomic<bool> completed{false};
            DWORD             submit_tid   = 0u;
            std::wstring      target_path;
            const uint8_t*    data         = nullptr;
            size_t            size         = 0u;
            bool              fallback_ran = false;
            bool              fallback_ok  = false;
        };

        struct SubmitUnwindGuard {
            std::atomic<uint32_t>*           pending_ptr = nullptr;
            std::shared_ptr<SyncFallbackCtx> fb_ctx;

            SubmitUnwindGuard(std::atomic<uint32_t>* p, std::shared_ptr<SyncFallbackCtx> c) noexcept
                : pending_ptr(p), fb_ctx(std::move(c)) {}
            SubmitUnwindGuard(const SubmitUnwindGuard&) = delete;
            SubmitUnwindGuard& operator=(const SubmitUnwindGuard&) = delete;
            SubmitUnwindGuard(SubmitUnwindGuard&&) = delete;
            SubmitUnwindGuard& operator=(SubmitUnwindGuard&&) = delete;

            ~SubmitUnwindGuard() noexcept {
                if (!fb_ctx || !pending_ptr) return;
                if (!fb_ctx->armed.load(std::memory_order_acquire)) return;
                if (!fb_ctx->completed.exchange(true, std::memory_order_acq_rel)) {
                    if (fb_ctx->in_submit.load(std::memory_order_acquire) &&
                        GetCurrentThreadId() == fb_ctx->submit_tid) {
                        fb_ctx->fallback_ran = true;
                        fb_ctx->fallback_ok =
                            WriteAtomicDirectW(fb_ctx->target_path, fb_ctx->data, fb_ctx->size);
                    }
                    pending_ptr->fetch_sub(1u, std::memory_order_release);
                }
            }
        };

        std::shared_ptr<SyncFallbackCtx> fb_ctx;
        eng::save::SaveCommitRequest req{};
        bool prepared = false;
        try {
            fb_ctx = std::make_shared<SyncFallbackCtx>();
            fb_ctx->submit_tid  = GetCurrentThreadId();
            fb_ctx->target_path = h->target_path;
            fb_ctx->data        = h->buf.data();
            fb_ctx->size        = h->buf.size();

            eng::save::ShardedSavePayload payload{};
            payload.shards.resize(1u);

            std::atomic<uint32_t>* pending_ptr = &pending_commits_;
            auto unwind = std::make_shared<SubmitUnwindGuard>(pending_ptr, fb_ctx);

            req.on_complete = [pending_ptr, fb_ctx, unwind](bool commit_ok, uint64_t) noexcept {
                if (!fb_ctx->completed.exchange(true, std::memory_order_acq_rel)) {
                    if (!commit_ok && fb_ctx->in_submit.load(std::memory_order_acquire) &&
                        GetCurrentThreadId() == fb_ctx->submit_tid) {
                        fb_ctx->fallback_ran = true;
                        fb_ctx->fallback_ok =
                            WriteAtomicDirectW(fb_ctx->target_path, fb_ctx->data, fb_ctx->size);
                    }
                    pending_ptr->fetch_sub(1u, std::memory_order_release);
                }
            };

            payload.shards[0].bytes       = std::move(h->buf);
            payload.shards[0].start_index = 0u;
            payload.shards[0].end_index   = 1u;
            req.target_path               = std::move(h->target_path);
            req.payload                   = std::move(payload);
            req.mode                      = eng::save::SaveCommitMode::AsyncBackground;
            prepared                      = true;
        } catch (...) {
            prepared = false;
        }

        if (!prepared) {
            sync_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
            ok = WriteAtomicDirectW(h->target_path, h->buf.data(), h->buf.size());
            if (ok) {
                spooled_saves_.fetch_add(1u, std::memory_order_relaxed);
                spooled_bytes_.fetch_add(nbytes, std::memory_order_relaxed);
            }
        } else {
            pending_commits_.fetch_add(1u, std::memory_order_acq_rel);
            fb_ctx->armed.store(true, std::memory_order_release);
            try {
                ok = spool_.submit(std::move(req));
            } catch (...) {
                ok = false;
            }
            if (!ok) {
                req.on_complete = nullptr;
            }
            fb_ctx->in_submit.store(false, std::memory_order_release);
            if (ok) {
                spooled_saves_.fetch_add(1u, std::memory_order_relaxed);
                spooled_bytes_.fetch_add(nbytes, std::memory_order_relaxed);
            } else {
                sync_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                if (fb_ctx->fallback_ran && fb_ctx->fallback_ok) {
                    ok = true;
                    spooled_saves_.fetch_add(1u, std::memory_order_relaxed);
                    spooled_bytes_.fetch_add(nbytes, std::memory_order_relaxed);
                }
            }
        }
    }

    out_ret = ok ? 1 : 0;
    return true;
}

int64_t PhysfsAsyncSaveSpool::WriteBytes(void* handle, const void* buf, uint64_t len) {
    int64_t ret = -1;
    return TryWriteBytes(handle, buf, len, ret) ? ret : -1;
}

int64_t PhysfsAsyncSaveSpool::WriteObjects(void* handle, const void* buf, uint32_t obj_sz, uint32_t obj_cnt) {
    int64_t ret = -1;
    return TryWriteObjects(handle, buf, obj_sz, obj_cnt, ret) ? ret : -1;
}

int PhysfsAsyncSaveSpool::FlushHandle(void* handle) noexcept {
    int ret = 0;
    return TryFlushHandle(handle, ret) ? ret : 0;
}

int PhysfsAsyncSaveSpool::SetBufferHandle(void* handle, uint64_t bufsize) noexcept {
    int ret = 0;
    return TrySetBufferHandle(handle, bufsize, ret) ? ret : 0;
}

int PhysfsAsyncSaveSpool::EofHandle(void* handle) const noexcept {
    int ret = 1;
    return TryEofHandle(handle, ret) ? ret : 1;
}

int64_t PhysfsAsyncSaveSpool::TellHandle(void* handle) const noexcept {
    int64_t ret = -1;
    return TryTellHandle(handle, ret) ? ret : -1;
}

int PhysfsAsyncSaveSpool::SeekHandle(void* handle, uint64_t pos) {
    int ret = 0;
    return TrySeekHandle(handle, pos, ret) ? ret : 0;
}

int64_t PhysfsAsyncSaveSpool::FileLengthHandle(void* handle) const noexcept {
    int64_t ret = -1;
    return TryFileLengthHandle(handle, ret) ? ret : -1;
}

int PhysfsAsyncSaveSpool::CloseSpoolHandle(void* handle) {
    int ret = 0;
    return TryCloseSpoolHandle(handle, ret) ? ret : 0;
}

bool PhysfsAsyncSaveSpool::InstallHooks(uintptr_t host_base, const PhysfsAsyncSaveSpoolConfig& cfg) {
    if (!host_base || !cfg.should_spool_path) return false;

    PhysfsAsyncSaveSpool* expected = nullptr;
    if (!g_active_instance.compare_exchange_strong(expected, this, std::memory_order_acq_rel)) {
        return (expected == this) && active_.load(std::memory_order_acquire);
    }

    struct InstanceResetGuard {
        PhysfsAsyncSaveSpool* self;
        bool committed = false;
        ~InstanceResetGuard() noexcept {
            if (!committed) {
                PhysfsAsyncSaveSpool* exp = self;
                g_active_instance.compare_exchange_strong(exp, nullptr, std::memory_order_acq_rel);
            }
        }
    } inst_guard{this, false};

    ConfigureLimits(cfg.max_spool_bytes, cfg.initial_reserve_bytes);
    flush_before_open_write_  = cfg.flush_before_open_write;
    should_spool_path_        = cfg.should_spool_path;
    should_barrier_path_      = cfg.should_barrier_path;
    should_barrier_wide_path_ = cfg.should_barrier_wide_path;
    is_bypass_active_         = cfg.is_bypass_active;

    void* p_open_write  = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_openWrite",      "?PHYSFS_openWrite@@");
    void* p_write_bytes = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_writeBytes",     "?PHYSFS_writeBytes@@");
    void* p_write       = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_write",          "?PHYSFS_write@@");
    void* p_flush       = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_flush",          "?PHYSFS_flush@@");
    void* p_set_buffer  = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_setBuffer",      "?PHYSFS_setBuffer@@");
    void* p_eof         = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_eof",            "?PHYSFS_eof@@");
    void* p_read_bytes  = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_readBytes",      "?PHYSFS_readBytes@@");
    void* p_read        = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_read",           "?PHYSFS_read@@");
    void* p_tell        = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_tell",           "?PHYSFS_tell@@");
    void* p_seek        = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_seek",           "?PHYSFS_seek@@");
    void* p_file_len    = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_fileLength",     "?PHYSFS_fileLength@@");
    void* p_close       = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_close",          "?PHYSFS_close@@");
    void* p_get_wdir    = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_getWriteDir",    "?PHYSFS_getWriteDir@@");
    void* p_open_read   = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_openRead",       "?PHYSFS_openRead@@");
    void* p_open_append = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_openAppend",     "?PHYSFS_openAppend@@");
    void* p_delete      = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_delete",         "?PHYSFS_delete@@");
    void* p_stat        = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_stat",           "?PHYSFS_stat@@");
    void* p_exists       = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_exists",         "?PHYSFS_exists@@");
    void* p_get_real_dir = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_getRealDir",     "?PHYSFS_getRealDir@@");
    void* p_enumerate    = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_enumerate",      "?PHYSFS_enumerate@@");
    void* p_enum_files  = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_enumerateFiles", "?PHYSFS_enumerateFiles@@");
    void* p_deinit      = ResolveHostExportByNameOrPrefix(host_base, "PHYSFS_deinit",         "?PHYSFS_deinit@@");

    if (!p_open_write || !p_write_bytes || !p_flush || !p_tell ||
        !p_seek || !p_file_len || !p_close || !p_get_wdir) {
        return false;
    }

    uint32_t hooks = 0u;
    {
        eng::patch::PatchTransaction tx(true);
        bool hooked_do_open = false;

        if (void* p_do_open = DecodeTailJmpDoOpenWrite(p_open_write)) {
            if (!HookPhysfsExport("CKIT_PHYSFS_doOpenWrite", p_do_open,
                                  reinterpret_cast<void*>(&DetourPhysfsDoOpenWrite), g_orig_do_open_write)) {
                return false;
            }
            ++hooks;
            hooked_do_open = true;
        } else {
            if (!HookPhysfsExport("CKIT_PHYSFS_openWrite", p_open_write,
                                  reinterpret_cast<void*>(&DetourPhysfsOpenWrite), g_orig_open_write)) {
                return false;
            }
            ++hooks;
        }

        if (!HookPhysfsExport("CKIT_PHYSFS_writeBytes", p_write_bytes,
                              reinterpret_cast<void*>(&DetourPhysfsWriteBytes), g_orig_write_bytes)) return false;
        ++hooks;

        if (p_write) {
            if (!HookPhysfsExport("CKIT_PHYSFS_write", p_write,
                                  reinterpret_cast<void*>(&DetourPhysfsWrite), g_orig_write)) {
                return false;
            }
            ++hooks;
        }

        if (!HookPhysfsExport("CKIT_PHYSFS_flush", p_flush,
                              reinterpret_cast<void*>(&DetourPhysfsFlush), g_orig_flush)) return false;
        ++hooks;

        if (!cfg.skip_set_buffer_hook && p_set_buffer &&
            HookPhysfsExport("CKIT_PHYSFS_setBuffer", p_set_buffer,
                             reinterpret_cast<void*>(&DetourPhysfsSetBuffer), g_orig_set_buffer)) {
            ++hooks;
        }
        if (p_eof && HookPhysfsExport("CKIT_PHYSFS_eof", p_eof,
                                      reinterpret_cast<void*>(&DetourPhysfsEof), g_orig_eof)) {
            ++hooks;
        }
        if (p_read_bytes && HookPhysfsExport("CKIT_PHYSFS_readBytes", p_read_bytes,
                                             reinterpret_cast<void*>(&DetourPhysfsReadBytes), g_orig_read_bytes)) {
            ++hooks;
        }
        if (p_read && HookPhysfsExport("CKIT_PHYSFS_read", p_read,
                                       reinterpret_cast<void*>(&DetourPhysfsRead), g_orig_read)) {
            ++hooks;
        }

        if (!HookPhysfsExport("CKIT_PHYSFS_tell", p_tell,
                              reinterpret_cast<void*>(&DetourPhysfsTell), g_orig_tell)) return false;
        ++hooks;

        if (!HookPhysfsExport("CKIT_PHYSFS_seek", p_seek,
                              reinterpret_cast<void*>(&DetourPhysfsSeek), g_orig_seek)) return false;
        ++hooks;

        if (!HookPhysfsExport("CKIT_PHYSFS_fileLength", p_file_len,
                              reinterpret_cast<void*>(&DetourPhysfsFileLength), g_orig_file_length)) return false;
        ++hooks;

        if (!HookPhysfsExport("CKIT_PHYSFS_close", p_close,
                              reinterpret_cast<void*>(&DetourPhysfsClose), g_orig_close)) return false;
        ++hooks;

        g_get_write_dir = reinterpret_cast<FnPhysfsGetWriteDir>(p_get_wdir);

        if (p_open_read && HookPhysfsExport("CKIT_PHYSFS_openRead_bar", p_open_read,
                                            reinterpret_cast<void*>(&DetourPhysfsOpenRead), g_orig_open_read)) ++hooks;
        if (!hooked_do_open && p_open_append &&
            HookPhysfsExport("CKIT_PHYSFS_openAppend_bar", p_open_append,
                             reinterpret_cast<void*>(&DetourPhysfsOpenAppend), g_orig_open_append)) ++hooks;
        if (p_delete && HookPhysfsExport("CKIT_PHYSFS_delete_bar", p_delete,
                                         reinterpret_cast<void*>(&DetourPhysfsDelete), g_orig_delete)) ++hooks;
        if (p_stat && HookPhysfsExport("CKIT_PHYSFS_stat_bar", p_stat,
                                       reinterpret_cast<void*>(&DetourPhysfsStat), g_orig_stat)) ++hooks;
        void* p_find_exists = DecodeSubRsp28CallHelper(p_exists);
        void* p_find_real   = DecodeSubRsp28CallHelper(p_get_real_dir);
        bool hooked_find_dir = false;
        if (p_find_exists && p_find_exists == p_find_real) {
            if (HookPhysfsExport("CKIT_PHYSFS_findDir_bar", p_find_exists,
                                 reinterpret_cast<void*>(&DetourPhysfsFindDir), g_orig_find_dir)) {
                ++hooks;
                hooked_find_dir = true;
            }
        }
        if (!hooked_find_dir) {
            if (p_exists && HookPhysfsExport("CKIT_PHYSFS_exists_bar", p_exists,
                                             reinterpret_cast<void*>(&DetourPhysfsExists), g_orig_exists)) ++hooks;
            if (p_get_real_dir && HookPhysfsExport("CKIT_PHYSFS_getRealDir_bar", p_get_real_dir,
                                                   reinterpret_cast<void*>(&DetourPhysfsGetRealDir), g_orig_get_real_dir)) ++hooks;
        }
        if (p_enumerate && HookPhysfsExport("CKIT_PHYSFS_enumerate_bar", p_enumerate,
                                            reinterpret_cast<void*>(&DetourPhysfsEnumerate), g_orig_enumerate)) ++hooks;
        if (p_enum_files && HookPhysfsExport("CKIT_PHYSFS_enumFiles_bar", p_enum_files,
                                             reinterpret_cast<void*>(&DetourPhysfsEnumFiles), g_orig_enum_files)) ++hooks;
        if (p_deinit && HookPhysfsExport("CKIT_PHYSFS_deinit_bar", p_deinit,
                                         reinterpret_cast<void*>(&DetourPhysfsDeinit), g_orig_deinit)) ++hooks;

        if (cfg.hook_win32_file_barriers) {
            const uintptr_t move_slot = eng::patch::ResolveIatSlotSafe(host_base, "kernel32.dll", "MoveFileExW");
            void* pre_move = nullptr;
            if (move_slot && eng::patch::SafeReadBytes(move_slot, &pre_move, sizeof(pre_move)) &&
                pre_move && pre_move != reinterpret_cast<void*>(&DetourMoveFileExW)) {
                g_orig_move_file_ex_w.store(reinterpret_cast<FnMoveFileExW>(pre_move), std::memory_order_release);
                void* iat_orig = pre_move;
                if (eng::patch::InstallIatHook("CKIT_IAT_MoveFileExW_bar", host_base, "kernel32.dll", "MoveFileExW",
                                               reinterpret_cast<void*>(&DetourMoveFileExW), &iat_orig, true)) {
                    if (iat_orig && iat_orig != reinterpret_cast<void*>(&DetourMoveFileExW)) {
                        g_orig_move_file_ex_w.store(reinterpret_cast<FnMoveFileExW>(iat_orig), std::memory_order_release);
                    }
                    ++hooks;
                }
            }
            const uintptr_t del_slot = eng::patch::ResolveIatSlotSafe(host_base, "kernel32.dll", "DeleteFileW");
            void* pre_del = nullptr;
            if (del_slot && eng::patch::SafeReadBytes(del_slot, &pre_del, sizeof(pre_del)) &&
                pre_del && pre_del != reinterpret_cast<void*>(&DetourDeleteFileW)) {
                g_orig_delete_file_w.store(reinterpret_cast<FnDeleteFileW>(pre_del), std::memory_order_release);
                void* iat_orig = pre_del;
                if (eng::patch::InstallIatHook("CKIT_IAT_DeleteFileW_bar", host_base, "kernel32.dll", "DeleteFileW",
                                               reinterpret_cast<void*>(&DetourDeleteFileW), &iat_orig, true)) {
                    if (iat_orig && iat_orig != reinterpret_cast<void*>(&DetourDeleteFileW)) {
                        g_orig_delete_file_w.store(reinterpret_cast<FnDeleteFileW>(iat_orig), std::memory_order_release);
                    }
                    ++hooks;
                }
            }
        }

        (void)spool_.RegisterForProcessExitFlush();
        if (cfg.install_exit_process_barrier) {
            if (eng::save::InstallProcessExitFlushBarrier(host_base)) {
                ++hooks;
            }
        }

        hooks_installed_.store(hooks, std::memory_order_release);
        active_.store(true, std::memory_order_release);
        inst_guard.committed = true;
        tx.Commit();
    }

    if (cfg.register_vfs_save_barrier) {
        ckit::vfs::SetSaveGamesBarrierCallback(&StaticVfsSaveBarrier);
        registered_vfs_barrier_ = true;
    }

    return true;
}

void PhysfsAsyncSaveSpool::FlushBarrier() noexcept {
    if (pending_commits_.load(std::memory_order_acquire) != 0u) {
        barrier_flushes_.fetch_add(1u, std::memory_order_relaxed);
    }
    spool_.barrier_flush();
}

bool PhysfsAsyncSaveSpool::FlushBarrierTimeout(uint32_t timeout_ms) noexcept {
    if (pending_commits_.load(std::memory_order_acquire) != 0u) {
        barrier_flushes_.fetch_add(1u, std::memory_order_relaxed);
    }
    return spool_.barrier_flush_timeout(timeout_ms);
}

void PhysfsAsyncSaveSpool::Shutdown(bool process_terminating) noexcept {
    active_.store(false, std::memory_order_release);
    if (registered_vfs_barrier_) {
        ckit::vfs::SetSaveGamesBarrierCallback(nullptr);
        registered_vfs_barrier_ = false;
    }
    PhysfsAsyncSaveSpool* expected = this;
    const bool was_active =
        g_active_instance.compare_exchange_strong(expected, nullptr, std::memory_order_seq_cst);

    if (!process_terminating && was_active) {
        uint32_t spins = 0u;
        while (g_active_detour_readers.load(std::memory_order_acquire) != 0u) {
            if (++spins < 1000u) {
                YieldProcessor();
            } else {
                Sleep(1u);
            }
        }
    }

    spool_.UnregisterFromProcessExitFlush();
    spool_.shutdown(process_terminating);

    if (!process_terminating) {
        ScopedSrwExclusive lk(reinterpret_cast<SRWLOCK*>(&handles_srw_storage_));
        for (auto& kv : handles_) {
            delete kv.second;
        }
        handles_.clear();
        active_handles_.store(0u, std::memory_order_release);
    }
}

PhysfsAsyncSaveSpoolStats PhysfsAsyncSaveSpool::Stats() const noexcept {
    PhysfsAsyncSaveSpoolStats st{};
    st.hooks_installed = hooks_installed_.load(std::memory_order_relaxed);
    st.active          = active_.load(std::memory_order_acquire);
    st.active_handles  = active_handles_.load(std::memory_order_relaxed);
    st.pending_commits = pending_commits_.load(std::memory_order_relaxed);
    st.spooled_saves   = spooled_saves_.load(std::memory_order_relaxed);
    st.spooled_bytes   = spooled_bytes_.load(std::memory_order_relaxed);
    st.barrier_flushes = barrier_flushes_.load(std::memory_order_relaxed);
    st.sync_fallbacks  = sync_fallbacks_.load(std::memory_order_relaxed);

    const auto t = spool_.telemetry();
    st.commits_submitted   = t.jobs_submitted;
    st.commits_completed   = t.jobs_completed;
    st.commits_failed      = t.jobs_failed;
    st.last_raw_bytes      = t.last_raw_bytes;
    st.last_handoff_us     = t.last_handoff_us;
    st.last_disk_commit_us = t.last_disk_commit_us;
    return st;
}

}
