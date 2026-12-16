#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace iearc::vision {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;  // [height * width * 3] R,G,B order
};

struct VisionConfig {
    std::string projector_type = "qwen3vl_merger";
    std::size_t image_size = 768;
    std::size_t patch_size = 16;
    std::size_t spatial_merge_size = 2;
    std::size_t hidden_size = 1152;
    std::size_t ffn_size = 4304;
    std::size_t n_layers = 27;
    std::size_t n_heads = 16;
    std::size_t projection_dim = 2048;
    float eps = 1e-6f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
};

struct VisionEncoding {
    std::size_t n_tokens = 0;       // (grid_h / 2) * (grid_w / 2)
    std::size_t grid_h = 0;         // height / patch_size
    std::size_t grid_w = 0;         // width / patch_size
    std::size_t embd_dim = 0;       // projection_dim (2048)
    std::vector<float> embeddings;  // [n_tokens * embd_dim] FP32
    double elapsed_ms = 0.0;
};

// Base64 decoder for OpenAI `data:image/...;base64,...` payloads
std::vector<std::uint8_t> decode_base64(std::string_view b64);

// Decode PNG / JPEG / BMP / GIF / WebP from memory or file via Windows WIC (zero external deps!)
RgbImage decode_image_bytes(const std::uint8_t* data, std::size_t size);
RgbImage decode_image_file(const std::string& path);

// Aspect-ratio-preserving resize to multiples of `align` (32 for Qwen3-VL/Qwen4), capped to `max_pixels`
RgbImage resize_image_aligned(const RgbImage& src, int align = 32, int max_pixels = 768 * 768);

// Bilinear ALIGN_CORNERS resize of 2D position embeddings [src_side, src_side, D] -> [grid_h, grid_w, D]
// laid out in Qwen3-VL 2x2 spatial-merge macro-block order!
void interpolate_pos_embd_2x2(
    const float* src_pos,
    std::size_t src_side,
    std::size_t D,
    std::size_t grid_h,
    std::size_t grid_w,
    float* dst_pos);

// Zero-VRAM-footprint mmap Vision Encoder for Qwen4 / Qwen3-VL `mmproj-F16.gguf`:
// Streams each ViT block's FP16 weights through a tiny reusable ~32 MiB USM Device buffer
// and runs all 27 blocks + qwen3vl_merger on Intel Arc B390 GPU!
class QwenVisionEncoder {
public:
    QwenVisionEncoder() = default;
    ~QwenVisionEncoder();

    QwenVisionEncoder(const QwenVisionEncoder&) = delete;
    QwenVisionEncoder& operator=(const QwenVisionEncoder&) = delete;
    QwenVisionEncoder(QwenVisionEncoder&& other) noexcept;
    QwenVisionEncoder& operator=(QwenVisionEncoder&& other) noexcept;

    static QwenVisionEncoder load_gguf(
        DeviceContext& ctx,
        const std::string& mmproj_path,
        MemoryTracker* tracker = nullptr);

    bool is_loaded() const noexcept { return ctx_ != nullptr && map_base_ != nullptr; }
    const VisionConfig& config() const noexcept { return cfg_; }

    // Encodes an RGB image into [n_tokens, projection_dim] FP32 embeddings ready for LLM injection
    VisionEncoding encode_rgb(const RgbImage& img, int max_pixels = 768 * 768);
    VisionEncoding encode_file(const std::string& path, int max_pixels = 768 * 768);
    VisionEncoding encode_data_url(std::string_view url, int max_pixels = 768 * 768);

private:
    struct GgufTensorRef {
        const std::uint8_t* data = nullptr;
        std::uint32_t ggml_type = 0;  // 0=F32, 1=F16
        std::uint64_t dims[4] = {1, 1, 1, 1};
        std::uint32_t ndim = 0;
        std::size_t byte_size = 0;
    };

    const GgufTensorRef& req(const std::string& name) const;
    void close() noexcept;

    DeviceContext* ctx_ = nullptr;
    MemoryTracker* tracker_ = nullptr;
    VisionConfig cfg_{};

    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
    const std::uint8_t* map_base_ = nullptr;
    std::size_t file_size_ = 0;
    std::unordered_map<std::string, GgufTensorRef> tensors_;

    // Tiny reusable USM Device buffers (~45 MiB total, zero permanent 840 MiB VRAM cost!)
    UsmBuffer w_stage_a_;   // reusable FP16 weight staging buffer (up to 4608*4608*2 = 42.5 MiB)
    UsmBuffer b_stage_;     // reusable F32 bias/norm staging buffer
    UsmBuffer b_stage2_;    // reusable F32 norm bias buffer
};

}  // namespace iearc::vision
