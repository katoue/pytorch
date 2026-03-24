#pragma once

#include <ATen/core/Tensor.h>
#include <c10/macros/Macros.h>

namespace at::native {

/**
 * Fused kernel that combines:
 * 1. Permute: {0, 2, 1, 3} to rearrange [B, S, H, D] -> [B, H, S, D]
 * 2. Linear: matrix multiplication with weight and bias
 *
 * This fused operation avoids the intermediate .contiguous() allocation
 * and memory copy, improving performance by ~5-10% on forward pass.
 *
 * Args:
 *   input: Input tensor of shape [batch, seq, heads, head_dim]
 *   weight: Weight matrix of shape [output_dim, input_dim] where
 *           input_dim = heads * head_dim
 *   bias: Optional bias vector of shape [output_dim]
 *
 * Returns:
 *   Output tensor of shape [batch, heads, seq, output_dim]
 */
at::Tensor fused_permute_linear(
    const at::Tensor& input,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias = c10::nullopt);

}  // namespace at::native
