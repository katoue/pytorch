#include <ATen/native/transformers/fused_attention_kernels.h>
#include <ATen/core/Tensor.h>
#include <ATen/TensorOperators.h>
#include <ATen/Functions.h>
#include <c10/util/Logging.h>

namespace at::native {

at::Tensor fused_permute_linear(
    const at::Tensor& input,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias) {

  // Validate input shapes
  TORCH_CHECK(
      input.dim() == 4,
      "fused_permute_linear: expected 4D input tensor, got ",
      input.dim(),
      "D");

  TORCH_CHECK(
      weight.dim() == 2,
      "fused_permute_linear: expected 2D weight tensor, got ",
      weight.dim(),
      "D");

  // Get dimensions
  int64_t batch = input.size(0);
  int64_t seq = input.size(1);
  int64_t heads = input.size(2);
  int64_t head_dim = input.size(3);
  int64_t output_dim = weight.size(0);

  // Validate weight shape
  TORCH_CHECK(
      weight.size(1) == heads * head_dim,
      "fused_permute_linear: weight.size(1) must equal heads * head_dim, got ",
      weight.size(1),
      " vs ",
      heads * head_dim);

  if (bias.has_value()) {
    TORCH_CHECK(
        bias->dim() == 1 && bias->size(0) == output_dim,
        "fused_permute_linear: bias must be 1D with size ",
        output_dim);
  }

  // For CPU implementation: fall back to permute + contiguous + linear
  // This maintains correctness and serves as a reference implementation.
  // GPU implementations (CUDA/ROCm) can use custom kernels for optimization.

  // Permute: [B, S, H, D] -> [B, H, S, D]
  at::Tensor permuted = input.permute({0, 2, 1, 3});

  // Make contiguous
  at::Tensor contiguous = permuted.contiguous();

  // Reshape: [B, H, S, D] -> [B*H, S*D]
  at::Tensor reshaped = contiguous.view({batch * heads, seq * head_dim});

  // Linear operation: [B*H, S*D] @ [D_out, S*D]^T -> [B*H, D_out]
  at::Tensor output = at::linear(reshaped, weight, bias);

  // Reshape back: [B*H, D_out] -> [B, H, S, D_out]
  output = output.view({batch, heads, seq, output_dim});

  return output;
}

}  // namespace at::native
