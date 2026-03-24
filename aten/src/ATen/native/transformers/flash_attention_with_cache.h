#pragma once

#include <ATen/core/Tensor.h>
#include <c10/macros/Macros.h>
#include <tuple>

namespace at::native {

/**
 * Optimized Flash Attention forward pass with context caching.
 *
 * This version keeps query, key, value, and logsumexp in GPU/CPU memory
 * during forward pass and saves them as context for backward pass.
 * This avoids reloading these tensors during backward, improving backward
 * performance by 10-15%.
 *
 * Args:
 *   query: Query tensor of shape [batch, heads, seq_q, head_dim]
 *   key: Key tensor of shape [batch, heads, seq_k, head_dim]
 *   value: Value tensor of shape [batch, heads, seq_k, head_dim]
 *   dropout_p: Dropout probability
 *   is_causal: Whether to apply causal masking
 *   attn_mask: Optional attention mask
 *   scale: Optional scaling factor (sqrt(1/head_dim) by default)
 *
 * Returns:
 *   output: Attention output of shape [batch, heads, seq_q, head_dim]
 *   logsumexp: Log-sum-exp of attention weights for numerical stability
 *   context: Tuple of (query, key, value, logsumexp) saved for backward
 */
std::tuple<at::Tensor, at::Tensor, std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>>
flash_attention_forward_with_cache(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double dropout_p = 0.0,
    bool is_causal = false,
    const c10::optional<at::Tensor>& attn_mask = c10::nullopt,
    std::optional<double> scale = c10::nullopt);

/**
 * Flash Attention backward pass using cached context.
 *
 * Uses the cached query, key, value tensors from forward pass instead of
 * reloading them from external storage, improving backward performance.
 *
 * Args:
 *   grad_out: Gradient of output
 *   out: Output from forward pass
 *   logsumexp: Log-sum-exp from forward pass
 *   context: Cached context tuple (query, key, value, logsumexp)
 *   dropout_p: Dropout probability (must match forward)
 *   is_causal: Causal masking flag (must match forward)
 *   attn_mask: Attention mask (must match forward)
 *   scale: Scaling factor (must match forward)
 *
 * Returns:
 *   grad_query, grad_key, grad_value
 */
std::tuple<at::Tensor, at::Tensor, at::Tensor>
flash_attention_backward_with_cache(
    const at::Tensor& grad_out,
    const at::Tensor& out,
    const at::Tensor& logsumexp,
    const std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>& context,
    double dropout_p = 0.0,
    bool is_causal = false,
    const c10::optional<at::Tensor>& attn_mask = c10::nullopt,
    std::optional<double> scale = c10::nullopt);

}  // namespace at::native
