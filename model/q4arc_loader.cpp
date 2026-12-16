#include "model/q4arc_loader.hpp"
#include "core/log.hpp"

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace iearc {

Q4ArcFile::~Q4ArcFile() {
    close();
}

Q4ArcFile::Q4ArcFile(Q4ArcFile&& other) noexcept
    : path_(std::move(other.path_)),
      header_(other.header_),
      metadata_json_(std::move(other.metadata_json_)),
      tensor_order_(std::move(other.tensor_order_)),
      tensors_(std::move(other.tensors_)),
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr)),
      mapped_base_(std::exchange(other.mapped_base_, nullptr)),
      mapped_size_(std::exchange(other.mapped_size_, 0)) {}

Q4ArcFile& Q4ArcFile::operator=(Q4ArcFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        header_ = other.header_;
        metadata_json_ = std::move(other.metadata_json_);
        tensor_order_ = std::move(other.tensor_order_);
        tensors_ = std::move(other.tensors_);
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
        mapped_base_ = std::exchange(other.mapped_base_, nullptr);
        mapped_size_ = std::exchange(other.mapped_size_, 0);
    }
    return *this;
}

void Q4ArcFile::close() noexcept {
#ifdef _WIN32
    if (mapped_base_) {
        UnmapViewOfFile(mapped_base_);
        mapped_base_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_base_ && mapped_size_ > 0) {
        munmap(mapped_base_, mapped_size_);
        mapped_base_ = nullptr;
    }
#endif
    mapped_size_ = 0;
    tensors_.clear();
    tensor_order_.clear();
    metadata_json_.clear();
}

Q4ArcFile Q4ArcFile::open(const std::string& path) {
    Q4ArcFile f;
    f.path_ = path;

#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
        nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open .q4arc file: " + path);
    }

    LARGE_INTEGER file_sz{};
    if (!GetFileSizeEx(hFile, &file_sz) || file_sz.QuadPart < static_cast<LONGLONG>(sizeof(Q4ArcHeader))) {
        CloseHandle(hFile);
        throw std::runtime_error("Invalid or truncated .q4arc file: " + path);
    }

    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        throw std::runtime_error("CreateFileMappingA failed for: " + path);
    }

    void* base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("MapViewOfFile failed for: " + path);
    }

    f.file_handle_ = hFile;
    f.mapping_handle_ = hMap;
    f.mapped_base_ = base;
    f.mapped_size_ = static_cast<std::size_t>(file_sz.QuadPart);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open .q4arc file: " + path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Q4ArcHeader))) {
        ::close(fd);
        throw std::runtime_error("Invalid or truncated .q4arc file: " + path);
    }
    void* base = mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) {
        throw std::runtime_error("mmap failed for: " + path);
    }
    f.mapped_base_ = base;
    f.mapped_size_ = static_cast<std::size_t>(st.st_size);
#endif

    const auto* bytes = static_cast<const std::uint8_t*>(f.mapped_base_);
    std::memcpy(&f.header_, bytes, sizeof(Q4ArcHeader));

    if (std::memcmp(f.header_.magic, kQ4ArcMagic, sizeof(kQ4ArcMagic)) != 0) {
        throw std::runtime_error("Invalid .q4arc magic header in: " + path);
    }
    if (f.header_.version != kQ4ArcVersion) {
        throw std::runtime_error("Unsupported .q4arc version: " + std::to_string(f.header_.version));
    }
    if (f.header_.alignment != kQ4ArcAlignment) {
        throw std::runtime_error("Unexpected .q4arc alignment (expected 64).");
    }
    if (f.header_.file_size > f.mapped_size_) {
        throw std::runtime_error("Truncated .q4arc file: header file_size exceeds actual file size.");
    }
    if ((f.header_.data_offset % kQ4ArcAlignment) != 0) {
        throw std::runtime_error("Unaligned .q4arc data_offset.");
    }
    if (f.header_.metadata_offset + f.header_.metadata_size > f.mapped_size_) {
        throw std::runtime_error("Corrupt .q4arc metadata bounds.");
    }
    if (f.header_.tensor_table_offset + f.header_.tensor_table_size > f.mapped_size_ ||
        f.header_.tensor_table_size != static_cast<std::uint64_t>(f.header_.n_tensors) * sizeof(Q4ArcTensorEntry)) {
        throw std::runtime_error("Corrupt .q4arc tensor table bounds.");
    }

    f.metadata_json_.assign(
        reinterpret_cast<const char*>(bytes + f.header_.metadata_offset),
        static_cast<std::size_t>(f.header_.metadata_size));

    const auto* entries = reinterpret_cast<const Q4ArcTensorEntry*>(bytes + f.header_.tensor_table_offset);
    f.tensor_order_.reserve(f.header_.n_tensors);
    f.tensors_.reserve(f.header_.n_tensors);

    for (std::uint32_t i = 0; i < f.header_.n_tensors; ++i) {
        const Q4ArcTensorEntry& e = entries[i];
        if ((e.data_offset % kQ4ArcAlignment) != 0) {
            throw std::runtime_error("Tensor data_offset is not 64-byte aligned.");
        }
        const std::uint64_t abs_offset = f.header_.data_offset + e.data_offset;
        if (abs_offset + e.byte_size > f.mapped_size_) {
            throw std::runtime_error("Tensor data exceeds .q4arc file bounds.");
        }

        // Safely extract null-terminated name
        std::size_t name_len = 0;
        while (name_len < sizeof(e.name) && e.name[name_len] != '\0') {
            ++name_len;
        }
        std::string name(e.name, name_len);

        TensorView view;
        view.name = name;
        view.dtype = static_cast<DType>(e.dtype);
        view.ndim = e.ndim;
        for (std::uint32_t d = 0; d < 4; ++d) {
            view.shape[d] = (d < e.ndim) ? e.shape[d] : 1;
        }
        // const_cast for uniform TensorView storage; mmap backing is read-only.
        view.data = const_cast<std::uint8_t*>(bytes + abs_offset);
        view.byte_size = static_cast<std::size_t>(e.byte_size);

        if ((reinterpret_cast<std::uintptr_t>(view.data) % kQ4ArcAlignment) != 0) {
            throw std::runtime_error("Mapped pointer for tensor '" + name + "' is not 64-byte aligned.");
        }

        f.tensor_order_.push_back(name);
        f.tensors_.emplace(std::move(name), std::move(view));
    }

    std::ostringstream oss;
    oss << "Loaded .q4arc '" << path << "' (" << format_bytes(f.mapped_size_)
        << ", " << f.header_.n_tensors << " tensors, 64B aligned mmap)";
    log_msg(LogLevel::Info, "loader", oss.str());
    return f;
}

bool Q4ArcFile::has_tensor(std::string_view name) const {
    return tensors_.find(std::string(name)) != tensors_.end();
}

const TensorView& Q4ArcFile::mmap_tensor(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    if (it == tensors_.end()) {
        throw std::out_of_range("Tensor not found in .q4arc: " + std::string(name));
    }
    return it->second;
}

UsmBuffer Q4ArcFile::materialize_tensor(
    std::string_view name,
    DeviceContext& ctx,
    TensorView& out_view,
    AllocKind kind,
    MemoryTracker* tracker) const {
    const TensorView& src = mmap_tensor(name);
    out_view = src;

    if (kind == AllocKind::External) {
        return UsmBuffer::wrap_external(src.data, src.byte_size, tracker);
    }

    UsmBuffer buf = UsmBuffer::allocate(ctx, src.byte_size, kind, tracker, src.name);
    if (kind == AllocKind::Device) {
        ctx.queue().memcpy(buf.data(), src.data, src.byte_size).wait_and_throw();
    } else {
        std::memcpy(buf.data(), src.data, src.byte_size);
    }
    out_view.data = buf.data();
    return buf;
}

}  // namespace iearc
