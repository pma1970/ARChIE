#include "vision/qwen_vision.hpp"
#include "core/log.hpp"
#include "kernels/gemm_q4_sycl.hpp"
#include "vision/vision_kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#endif

namespace iearc::vision {

namespace {

inline std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

struct Cursor {
    const std::uint8_t* p;
    const std::uint8_t* end;

    template <typename T>
    T read() {
        if (static_cast<std::size_t>(end - p) < sizeof(T)) {
            throw std::runtime_error("Unexpected EOF in mmproj GGUF header.");
        }
        T v{};
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    std::string read_str() {
        const std::uint64_t n = read<std::uint64_t>();
        if (static_cast<std::size_t>(end - p) < n) {
            throw std::runtime_error("Unexpected EOF reading mmproj GGUF string.");
        }
        std::string s(reinterpret_cast<const char*>(p), static_cast<std::size_t>(n));
        p += n;
        return s;
    }

    void skip_val(std::uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3:         p += 2; break;
            case 4: case 5: case 6: p += 4; break;
            case 10: case 11: case 12: p += 8; break;
            case 8: (void)read_str(); break;
            case 9: {
                const std::uint32_t et = read<std::uint32_t>();
                const std::uint64_t cnt = read<std::uint64_t>();
                for (std::uint64_t i = 0; i < cnt; ++i) skip_val(et);
                break;
            }
            default:
                throw std::runtime_error("Unknown GGUF value type in mmproj.");
        }
    }
};

}  // namespace

std::vector<std::uint8_t> decode_base64(std::string_view b64) {
    static const std::int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<std::uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    std::uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : b64) {
        if (c == '=') break;
        const std::int8_t d = kDec[c];
        if (d < 0) continue;
        val = (val << 6) | static_cast<std::uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<std::uint8_t>((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

RgbImage decode_image_bytes(const std::uint8_t* data, std::size_t size) {
#ifdef _WIN32
    const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr_com);

    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* converter = nullptr;
    RgbImage img{};

    auto cleanup = [&]() {
        if (converter) converter->Release();
        if (frame) frame->Release();
        if (decoder) decoder->Release();
        if (stream) stream->Release();
        if (factory) factory->Release();
        if (did_init) CoUninitialize();
    };

    try {
        HRESULT hr = CoCreateInstance(
            CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory));
        if (FAILED(hr)) throw std::runtime_error("WIC CoCreateInstance failed.");

        hr = factory->CreateStream(&stream);
        if (FAILED(hr)) throw std::runtime_error("WIC CreateStream failed.");
        hr = stream->InitializeFromMemory(const_cast<BYTE*>(data), static_cast<DWORD>(size));
        if (FAILED(hr)) throw std::runtime_error("WIC InitializeFromMemory failed.");

        hr = factory->CreateDecoderFromStream(
            stream, nullptr, WICDecodeMetadataCacheOnLoad, &decoder);
        if (FAILED(hr)) throw std::runtime_error("WIC failed to decode image bytes.");

        hr = decoder->GetFrame(0, &frame);
        if (FAILED(hr)) throw std::runtime_error("WIC GetFrame(0) failed.");

        UINT w = 0, h = 0;
        frame->GetSize(&w, &h);
        if (w == 0 || h == 0) throw std::runtime_error("Decoded image has zero dimensions.");

        hr = factory->CreateFormatConverter(&converter);
        if (FAILED(hr)) throw std::runtime_error("WIC CreateFormatConverter failed.");
        hr = converter->Initialize(
            frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
            nullptr, 0.0, WICBitmapPaletteTypeCustom);
        if (FAILED(hr)) throw std::runtime_error("WIC format conversion to 24bppRGB failed.");

        img.width = static_cast<int>(w);
        img.height = static_cast<int>(h);
        img.rgb.resize(static_cast<std::size_t>(w) * h * 3);
        const UINT stride = w * 3;
        hr = converter->CopyPixels(nullptr, stride, static_cast<UINT>(img.rgb.size()), img.rgb.data());
        if (FAILED(hr)) throw std::runtime_error("WIC CopyPixels failed.");
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    return img;
#else
    (void)data; (void)size;
    throw std::runtime_error("decode_image_bytes requires Windows WIC.");
#endif
}

RgbImage decode_image_file(const std::string& path) {
#ifdef _WIN32
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open image file: " + path);
    }
    LARGE_INTEGER li{};
    GetFileSizeEx(hFile, &li);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(li.QuadPart));
    DWORD read_bytes = 0;
    const BOOL ok = ReadFile(hFile, buf.data(), static_cast<DWORD>(buf.size()), &read_bytes, nullptr);
    CloseHandle(hFile);
    if (!ok || read_bytes != buf.size()) {
        throw std::runtime_error("Failed to read image file: " + path);
    }
    return decode_image_bytes(buf.data(), buf.size());
#else
    (void)path;
    throw std::runtime_error("decode_image_file requires Windows.");
#endif
}

RgbImage resize_image_aligned(const RgbImage& src, int align, int max_pixels) {
    if (src.width <= 0 || src.height <= 0) {
        throw std::invalid_argument("resize_image_aligned: empty image.");
    }
    double scale = 1.0;
    const double cur_pixels = static_cast<double>(src.width) * src.height;
    if (cur_pixels > static_cast<double>(max_pixels)) {
        scale = std::sqrt(static_cast<double>(max_pixels) / cur_pixels);
    }
    auto round_align = [&](double v) -> int {
        const int r = static_cast<int>(std::lround(v / align)) * align;
        return std::max(align, r);
    };
    const int dst_w = round_align(src.width * scale);
    const int dst_h = round_align(src.height * scale);

    if (dst_w == src.width && dst_h == src.height) {
        return src;
    }

    RgbImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.rgb.resize(static_cast<std::size_t>(dst_w) * dst_h * 3);

    // Clean bilinear resize
    const float sx = static_cast<float>(src.width) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(src.height) / static_cast<float>(dst_h);
    for (int y = 0; y < dst_h; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src.height - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float wy = fy - y0;
        for (int x = 0; x < dst_w; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src.width - 1));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float wx = fx - x0;

            const std::size_t i00 = (static_cast<std::size_t>(y0) * src.width + x0) * 3;
            const std::size_t i01 = (static_cast<std::size_t>(y0) * src.width + x1) * 3;
            const std::size_t i10 = (static_cast<std::size_t>(y1) * src.width + x0) * 3;
            const std::size_t i11 = (static_cast<std::size_t>(y1) * src.width + x1) * 3;
            const std::size_t out_i = (static_cast<std::size_t>(y) * dst_w + x) * 3;

            for (int c = 0; c < 3; ++c) {
                const float v0 = src.rgb[i00 + c] * (1.0f - wx) + src.rgb[i01 + c] * wx;
                const float v1 = src.rgb[i10 + c] * (1.0f - wx) + src.rgb[i11 + c] * wx;
                const float v = v0 * (1.0f - wy) + v1 * wy;
                dst.rgb[out_i + c] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
            }
        }
    }
    return dst;
}

void interpolate_pos_embd_2x2(
    const float* src_pos,
    std::size_t src_side,
    std::size_t D,
    std::size_t grid_h,
    std::size_t grid_w,
    float* dst_pos) {
    // Bilinear ALIGN_CORNERS resize from [src_side, src_side, D] into Qwen3-VL 2x2 macro-block order!
    const std::size_t bh = grid_h / 2;
    const std::size_t bw = grid_w / 2;
    std::size_t ptr = 0;
    for (std::size_t ty = 0; ty < bh; ++ty) {
        for (std::size_t tx = 0; tx < bw; ++tx) {
            for (std::size_t dy = 0; dy < 2; ++dy) {
                for (std::size_t dx = 0; dx < 2; ++dx) {
                    const std::size_t y = ty * 2 + dy;
                    const std::size_t x = tx * 2 + dx;
                    const float fy = (grid_h > 1)
                        ? (static_cast<float>(y) * static_cast<float>(src_side - 1) / static_cast<float>(grid_h - 1))
                        : 0.0f;
                    const float fx = (grid_w > 1)
                        ? (static_cast<float>(x) * static_cast<float>(src_side - 1) / static_cast<float>(grid_w - 1))
                        : 0.0f;
                    const std::size_t y0 = static_cast<std::size_t>(std::floor(fy));
                    const std::size_t y1 = std::min(y0 + 1, src_side - 1);
                    const std::size_t x0 = static_cast<std::size_t>(std::floor(fx));
                    const std::size_t x1 = std::min(x0 + 1, src_side - 1);
                    const float wy = fy - static_cast<float>(y0);
                    const float wx = fx - static_cast<float>(x0);
                    const float w00 = (1.0f - wy) * (1.0f - wx);
                    const float w01 = (1.0f - wy) * wx;
                    const float w10 = wy * (1.0f - wx);
                    const float w11 = wy * wx;

                    const float* p00 = src_pos + (y0 * src_side + x0) * D;
                    const float* p01 = src_pos + (y0 * src_side + x1) * D;
                    const float* p10 = src_pos + (y1 * src_side + x0) * D;
                    const float* p11 = src_pos + (y1 * src_side + x1) * D;
                    float* dst = dst_pos + ptr * D;
                    for (std::size_t d = 0; d < D; ++d) {
                        dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                    }
                    ++ptr;
                }
            }
        }
    }
}

QwenVisionEncoder::~QwenVisionEncoder() {
    close();
}

QwenVisionEncoder::QwenVisionEncoder(QwenVisionEncoder&& other) noexcept
    : ctx_(other.ctx_),
      tracker_(other.tracker_),
      cfg_(other.cfg_),
      file_handle_(other.file_handle_),
      map_handle_(other.map_handle_),
      map_base_(other.map_base_),
      file_size_(other.file_size_),
      tensors_(std::move(other.tensors_)),
      w_stage_a_(std::move(other.w_stage_a_)),
      b_stage_(std::move(other.b_stage_)),
      b_stage2_(std::move(other.b_stage2_)) {
    other.ctx_ = nullptr;
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
    other.map_base_ = nullptr;
}

QwenVisionEncoder& QwenVisionEncoder::operator=(QwenVisionEncoder&& other) noexcept {
    if (this != &other) {
        close();
        ctx_ = other.ctx_;
        tracker_ = other.tracker_;
        cfg_ = other.cfg_;
        file_handle_ = other.file_handle_;
        map_handle_ = other.map_handle_;
        map_base_ = other.map_base_;
        file_size_ = other.file_size_;
        tensors_ = std::move(other.tensors_);
        w_stage_a_ = std::move(other.w_stage_a_);
        b_stage_ = std::move(other.b_stage_);
        b_stage2_ = std::move(other.b_stage2_);
        other.ctx_ = nullptr;
        other.file_handle_ = nullptr;
        other.map_handle_ = nullptr;
        other.map_base_ = nullptr;
    }
    return *this;
}

void QwenVisionEncoder::close() noexcept {
#ifdef _WIN32
    if (map_base_) { UnmapViewOfFile(map_base_); map_base_ = nullptr; }
    if (map_handle_) { CloseHandle(static_cast<HANDLE>(map_handle_)); map_handle_ = nullptr; }
    if (file_handle_) { CloseHandle(static_cast<HANDLE>(file_handle_)); file_handle_ = nullptr; }
#endif
    ctx_ = nullptr;
}

const QwenVisionEncoder::GgufTensorRef& QwenVisionEncoder::req(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing tensor in mmproj GGUF: " + name);
    }
    return it->second;
}

QwenVisionEncoder QwenVisionEncoder::load_gguf(
    DeviceContext& ctx,
    const std::string& mmproj_path,
    MemoryTracker* tracker) {
    QwenVisionEncoder enc;
    enc.ctx_ = &ctx;
    enc.tracker_ = tracker;

#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        mmproj_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open mmproj GGUF: " + mmproj_path);
    }
    LARGE_INTEGER li{};
    GetFileSizeEx(hFile, &li);
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) { CloseHandle(hFile); throw std::runtime_error("CreateFileMapping failed for mmproj."); }
    void* base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(hMap); CloseHandle(hFile); throw std::runtime_error("MapViewOfFile failed for mmproj."); }
    enc.file_handle_ = hFile;
    enc.map_handle_ = hMap;
    enc.map_base_ = static_cast<const std::uint8_t*>(base);
    enc.file_size_ = static_cast<std::size_t>(li.QuadPart);
#else
    throw std::runtime_error("QwenVisionEncoder Win32 mmap required.");
#endif

    Cursor cur{enc.map_base_, enc.map_base_ + enc.file_size_};
    if (cur.read<std::uint32_t>() != 0x46554747u) {
        throw std::runtime_error("mmproj is not a valid GGUF file: " + mmproj_path);
    }
    (void)cur.read<std::uint32_t>();  // version
    const std::uint64_t n_tensors = cur.read<std::uint64_t>();
    const std::uint64_t n_kv = cur.read<std::uint64_t>();

    std::uint64_t alignment = 32;
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = cur.read_str();
        const std::uint32_t vt = cur.read<std::uint32_t>();
        if (key == "general.alignment" && vt == 4) {
            alignment = cur.read<std::uint32_t>();
        } else if (key == "clip.projector_type" && vt == 8) {
            enc.cfg_.projector_type = cur.read_str();
        } else if (key == "clip.vision.image_size" && vt == 4) {
            enc.cfg_.image_size = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.patch_size" && vt == 4) {
            enc.cfg_.patch_size = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.spatial_merge_size" && vt == 4) {
            enc.cfg_.spatial_merge_size = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.embedding_length" && vt == 4) {
            enc.cfg_.hidden_size = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.feed_forward_length" && vt == 4) {
            enc.cfg_.ffn_size = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.block_count" && vt == 4) {
            enc.cfg_.n_layers = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.attention.head_count" && vt == 4) {
            enc.cfg_.n_heads = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.projection_dim" && vt == 4) {
            enc.cfg_.projection_dim = cur.read<std::uint32_t>();
        } else if (key == "clip.vision.attention.layer_norm_epsilon" && vt == 6) {
            enc.cfg_.eps = cur.read<float>();
        } else if (key == "clip.vision.image_mean" && vt == 9) {
            const std::uint32_t et = cur.read<std::uint32_t>();
            const std::uint64_t cnt = cur.read<std::uint64_t>();
            for (std::uint64_t j = 0; j < cnt; ++j) {
                const float v = (et == 6) ? cur.read<float>() : 0.5f;
                if (j < 3) enc.cfg_.image_mean[j] = v;
            }
        } else if (key == "clip.vision.image_std" && vt == 9) {
            const std::uint32_t et = cur.read<std::uint32_t>();
            const std::uint64_t cnt = cur.read<std::uint64_t>();
            for (std::uint64_t j = 0; j < cnt; ++j) {
                const float v = (et == 6) ? cur.read<float>() : 0.5f;
                if (j < 3) enc.cfg_.image_std[j] = v;
            }
        } else {
            cur.skip_val(vt);
        }
    }

    struct RawEntry {
        std::string name;
        std::uint32_t ndim;
        std::uint64_t dims[4];
        std::uint32_t ttype;
        std::uint64_t rel_off;
    };
    std::vector<RawEntry> raw_list;
    raw_list.reserve(static_cast<std::size_t>(n_tensors));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        RawEntry re{};
        re.name = cur.read_str();
        re.ndim = cur.read<std::uint32_t>();
        for (std::uint32_t d = 0; d < 4; ++d) re.dims[d] = 1;
        for (std::uint32_t d = 0; d < re.ndim; ++d) re.dims[d] = cur.read<std::uint64_t>();
        re.ttype = cur.read<std::uint32_t>();
        re.rel_off = cur.read<std::uint64_t>();
        raw_list.push_back(std::move(re));
    }

    const std::uint64_t data_start = align_up_u64(static_cast<std::uint64_t>(cur.p - enc.map_base_), alignment);
    std::size_t max_w_bytes = 0;
    for (const auto& re : raw_list) {
        std::uint64_t numel = 1;
        for (std::uint32_t d = 0; d < re.ndim; ++d) numel *= re.dims[d];
        const std::size_t elem_b = (re.ttype == 0) ? 4 : 2;
        GgufTensorRef ref{};
        ref.data = enc.map_base_ + data_start + re.rel_off;
        ref.ggml_type = re.ttype;
        ref.ndim = re.ndim;
        for (std::uint32_t d = 0; d < 4; ++d) ref.dims[d] = re.dims[d];
        ref.byte_size = static_cast<std::size_t>(numel * elem_b);
        if (re.ttype == 1) max_w_bytes = std::max(max_w_bytes, ref.byte_size);
        enc.tensors_.emplace(re.name, ref);
    }

    // Allocate tiny reusable GPU weight staging buffer (~42 MiB max for mm.0.weight [4608,4608] F16!)
    const std::size_t max_b_bytes = std::max<std::size_t>(enc.cfg_.ffn_size, enc.cfg_.hidden_size * 4) * sizeof(float);
    enc.w_stage_a_ = UsmBuffer::allocate(ctx, std::max<std::size_t>(max_w_bytes, 1024), AllocKind::Device, tracker, "vis_w_stage");
    enc.b_stage_ = UsmBuffer::allocate(ctx, max_b_bytes, AllocKind::Device, tracker, "vis_b_stage");
    enc.b_stage2_ = UsmBuffer::allocate(ctx, max_b_bytes, AllocKind::Device, tracker, "vis_b_stage2");

    std::ostringstream oss;
    oss << "Loaded QwenVisionEncoder '" << mmproj_path << "' (" << format_bytes(enc.file_size_)
        << " mmap, " << enc.cfg_.n_layers << " ViT layers, hidden=" << enc.cfg_.hidden_size
        << " -> proj=" << enc.cfg_.projection_dim << ", GPU staging="
        << format_bytes(enc.w_stage_a_.bytes()) << ")";
    log_msg(LogLevel::Info, "vision", oss.str());
    return enc;
}

VisionEncoding QwenVisionEncoder::encode_rgb(const RgbImage& raw_img, int max_pixels) {
    if (!is_loaded()) {
        throw std::runtime_error("QwenVisionEncoder is not loaded.");
    }
    const auto t0 = std::chrono::steady_clock::now();
    sycl::queue& q = ctx_->queue();

    const int align = static_cast<int>(cfg_.patch_size * cfg_.spatial_merge_size);
    const RgbImage img = resize_image_aligned(raw_img, align, max_pixels);
    const std::size_t ps = cfg_.patch_size;
    const std::size_t sm = cfg_.spatial_merge_size;
    const std::size_t grid_h = static_cast<std::size_t>(img.height) / ps;
    const std::size_t grid_w = static_cast<std::size_t>(img.width) / ps;
    const std::size_t n_pos = grid_h * grid_w;
    const std::size_t n_vis = n_pos / (sm * sm);
    const std::size_t D = cfg_.hidden_size;
    const std::size_t F = cfg_.ffn_size;
    const std::size_t P = cfg_.projection_dim;
    const std::size_t head_dim = D / cfg_.n_heads;
    const std::size_t patch_dim = 3 * ps * ps;  // 768

    // 1. Extract normalized RGB patches in exact Qwen3-VL 2x2 macro-block order + (pos_y, pos_x)
    std::vector<float> patches_host(n_pos * patch_dim);
    std::vector<std::int32_t> pos_y_host(n_pos);
    std::vector<std::int32_t> pos_x_host(n_pos);
    {
        std::size_t ptr = 0;
        const std::size_t bh = grid_h / sm;
        const std::size_t bw = grid_w / sm;
        for (std::size_t ty = 0; ty < bh; ++ty) {
            for (std::size_t tx = 0; tx < bw; ++tx) {
                for (std::size_t dy = 0; dy < sm; ++dy) {
                    for (std::size_t dx = 0; dx < sm; ++dx) {
                        const std::size_t gy = ty * sm + dy;
                        const std::size_t gx = tx * sm + dx;
                        pos_y_host[ptr] = static_cast<std::int32_t>(gy);
                        pos_x_host[ptr] = static_cast<std::int32_t>(gx);
                        float* dst = patches_host.data() + ptr * patch_dim;
                        for (std::size_t ch = 0; ch < 3; ++ch) {
                            const float mean = cfg_.image_mean[ch];
                            const float inv_std = 1.0f / cfg_.image_std[ch];
                            for (std::size_t py = 0; py < ps; ++py) {
                                const std::size_t iy = gy * ps + py;
                                for (std::size_t px = 0; px < ps; ++px) {
                                    const std::size_t ix = gx * ps + px;
                                    const float pix =
                                        static_cast<float>(img.rgb[(iy * img.width + ix) * 3 + ch]) / 255.0f;
                                    dst[(ch * ps + py) * ps + px] = (pix - mean) * inv_std;
                                }
                            }
                        }
                        ++ptr;
                    }
                }
            }
        }
    }

    // 2. Sum temporal patch weights W0 + W1 (static image = 2 identical frames -> exact Conv3D!)
    const auto& pw0 = req("v.patch_embd.weight");
    const auto& pw1 = req("v.patch_embd.weight.1");
    std::vector<sycl::half> pw_sum(D * patch_dim);
    {
        const auto* h0 = reinterpret_cast<const sycl::half*>(pw0.data);
        const auto* h1 = reinterpret_cast<const sycl::half*>(pw1.data);
        for (std::size_t i = 0; i < pw_sum.size(); ++i) {
            pw_sum[i] = sycl::half(static_cast<float>(h0[i]) + static_cast<float>(h1[i]));
        }
    }

    // 3. Interpolate learned 2D position embeddings [48, 48, 1152] -> [n_pos, 1152] in 2x2 order
    const auto& pe_ref = req("v.position_embd.weight");
    const std::size_t src_side = static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(pe_ref.dims[1]))));
    std::vector<float> pos_embd_host(n_pos * D);
    interpolate_pos_embd_2x2(
        reinterpret_cast<const float*>(pe_ref.data), src_side, D, grid_h, grid_w, pos_embd_host.data());

    // 4. Temporary GPU activation buffers for this encode call (freed immediately on return!)
    auto x_dev = UsmBuffer::allocate(*ctx_, n_pos * D * sizeof(float), AllocKind::Device);
    auto xn_dev = UsmBuffer::allocate(*ctx_, n_pos * D * sizeof(float), AllocKind::Device);
    auto qkv_dev = UsmBuffer::allocate(*ctx_, n_pos * 3 * D * sizeof(float), AllocKind::Device);
    auto attn_dev = UsmBuffer::allocate(*ctx_, n_pos * D * sizeof(float), AllocKind::Device);
    auto ffn_dev = UsmBuffer::allocate(*ctx_, n_pos * std::max(F, D * 4) * sizeof(float), AllocKind::Device);
    auto patches_dev = UsmBuffer::allocate(*ctx_, n_pos * patch_dim * sizeof(float), AllocKind::Device);
    auto pos_y_dev = UsmBuffer::allocate(*ctx_, n_pos * sizeof(std::int32_t), AllocKind::Device);
    auto pos_x_dev = UsmBuffer::allocate(*ctx_, n_pos * sizeof(std::int32_t), AllocKind::Device);

    q.memcpy(patches_dev.data(), patches_host.data(), patches_host.size() * sizeof(float));
    q.memcpy(pos_y_dev.data(), pos_y_host.data(), n_pos * sizeof(std::int32_t));
    q.memcpy(pos_x_dev.data(), pos_x_host.data(), n_pos * sizeof(std::int32_t));

    // Patch embedding projection + bias + learned 2D position embedding
    q.memcpy(w_stage_a_.data(), pw_sum.data(), pw_sum.size() * sizeof(sycl::half));
    kernels::gemm_fp16_f32(q, patches_dev.as<float>(), w_stage_a_.as<sycl::half>(), x_dev.as<float>(), n_pos, D, patch_dim);
    const auto& pb_ref = req("v.patch_embd.bias");
    q.memcpy(b_stage_.data(), pb_ref.data, D * sizeof(float));
    add_bias_f32(q, x_dev.as<float>(), b_stage_.as<float>(), n_pos, D);
    q.memcpy(xn_dev.data(), pos_embd_host.data(), n_pos * D * sizeof(float));
    add_residual_inplace_f32(q, x_dev.as<float>(), xn_dev.as<float>(), n_pos * D);

    // Helper: stream one FP16 weight matrix + F32 bias into reusable GPU staging & run GEMM
    auto linear_f16_bias = [&](const std::string& w_name, const std::string& b_name,
                               const float* in_ptr, float* out_ptr, std::size_t M, std::size_t N, std::size_t K,
                               bool apply_gelu = false, const float* residual = nullptr) {
        const auto& wref = req(w_name);
        const auto& bref = req(b_name);
        q.memcpy(w_stage_a_.data(), wref.data, wref.byte_size);
        q.memcpy(b_stage_.data(), bref.data, bref.byte_size);
        kernels::gemm_fp16_f32(q, in_ptr, w_stage_a_.as<sycl::half>(), out_ptr, M, N, K, residual);
        if (apply_gelu) {
            add_bias_gelu_f32(q, out_ptr, b_stage_.as<float>(), M, N);
        } else {
            add_bias_f32(q, out_ptr, b_stage_.as<float>(), M, N);
        }
    };

    auto run_ln = [&](const std::string& w_name, const std::string& b_name,
                      const float* in_ptr, float* out_ptr, std::size_t M, std::size_t dim) {
        const auto& wref = req(w_name);
        const auto& bref = req(b_name);
        q.memcpy(b_stage_.data(), wref.data, wref.byte_size);
        q.memcpy(b_stage2_.data(), bref.data, bref.byte_size);
        layernorm_f32(q, in_ptr, b_stage_.as<float>(), b_stage2_.as<float>(), out_ptr, M, dim, cfg_.eps);
    };

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // 5. Run all 27 ViT blocks on Intel Arc B390 GPU!
    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        run_ln(p + "ln1.weight", p + "ln1.bias", x_dev.as<float>(), xn_dev.as<float>(), n_pos, D);

        linear_f16_bias(p + "attn_qkv.weight", p + "attn_qkv.bias", xn_dev.as<float>(), qkv_dev.as<float>(), n_pos, 3 * D, D);
        vision_rope_2d_qkv_f32(q, qkv_dev.as<float>(), pos_y_dev.as<std::int32_t>(), pos_x_dev.as<std::int32_t>(), n_pos, cfg_.n_heads, head_dim);
        vision_attn_bidir_f32(q, qkv_dev.as<float>(), attn_dev.as<float>(), n_pos, cfg_.n_heads, head_dim, attn_scale);
        linear_f16_bias(p + "attn_out.weight", p + "attn_out.bias", attn_dev.as<float>(), x_dev.as<float>(), n_pos, D, D, false, x_dev.as<float>());

        run_ln(p + "ln2.weight", p + "ln2.bias", x_dev.as<float>(), xn_dev.as<float>(), n_pos, D);
        linear_f16_bias(p + "ffn_up.weight", p + "ffn_up.bias", xn_dev.as<float>(), ffn_dev.as<float>(), n_pos, F, D, /*apply_gelu=*/true);
        linear_f16_bias(p + "ffn_down.weight", p + "ffn_down.bias", ffn_dev.as<float>(), x_dev.as<float>(), n_pos, D, F, false, x_dev.as<float>());
    }

    // 6. Post-LayerNorm + qwen3vl_merger: [n_pos, 1152] -> [n_vis, 4608] -> mm.0 (GELU) -> mm.2 -> [n_vis, 2048]
    run_ln("v.post_ln.weight", "v.post_ln.bias", x_dev.as<float>(), xn_dev.as<float>(), n_pos, D);
    const std::size_t merged_dim = D * sm * sm;  // 4608
    linear_f16_bias("mm.0.weight", "mm.0.bias", xn_dev.as<float>(), ffn_dev.as<float>(), n_vis, merged_dim, merged_dim, /*apply_gelu=*/true);

    auto out_dev = UsmBuffer::allocate(*ctx_, n_vis * P * sizeof(float), AllocKind::Device);
    linear_f16_bias("mm.2.weight", "mm.2.bias", ffn_dev.as<float>(), out_dev.as<float>(), n_vis, P, merged_dim);

    VisionEncoding res;
    res.n_tokens = n_vis;
    res.grid_h = grid_h;
    res.grid_w = grid_w;
    res.embd_dim = P;
    res.embeddings.resize(n_vis * P);
    q.memcpy(res.embeddings.data(), out_dev.data(), res.embeddings.size() * sizeof(float));
    q.wait_and_throw();

    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream oss;
    oss << "Encoded image " << img.width << "x" << img.height << " (" << n_pos << " patches -> "
        << n_vis << " vision tokens x " << P << ") in " << static_cast<int>(res.elapsed_ms) << " ms";
    log_msg(LogLevel::Info, "vision", oss.str());
    return res;
}

VisionEncoding QwenVisionEncoder::encode_file(const std::string& path, int max_pixels) {
    return encode_rgb(decode_image_file(path), max_pixels);
}

VisionEncoding QwenVisionEncoder::encode_data_url(std::string_view url, int max_pixels) {
    if (url.rfind("data:", 0) == 0) {
        const std::size_t comma = url.find(',');
        if (comma == std::string_view::npos) {
            throw std::invalid_argument("Malformed data: URL (missing comma).");
        }
        auto bytes = decode_base64(url.substr(comma + 1));
        return encode_rgb(decode_image_bytes(bytes.data(), bytes.size()), max_pixels);
    }
    if (url.rfind("file://", 0) == 0) {
        std::string p(url.substr(7));
        if (p.size() >= 3 && p[0] == '/' && p[2] == ':') p.erase(0, 1);
        return encode_file(p, max_pixels);
    }
    // Direct local file path fallback
    return encode_file(std::string(url), max_pixels);
}

}  // namespace iearc::vision
