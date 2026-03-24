#include <ATen/native/transformers/flash_attention_with_cache.h>
#include <ATen/native/transformers/attention.h>
#include <ATen/core/Tensor.h>
#include <ATen/TensorOperators.h>
#include <ATen/Functions.h>
#include <c10/util/Logging.h>

namespace at::native {

std::tuple<at::Tensor, at::Tensor, std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>>
flash_attention_forward_with_cache(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    double dropout_p,
    bool is_causal,
    const c10::optional<at::Tensor>& attn_mask,
    std::optional<double> scale) {

  // Validate inputs
  TORCH_CHECK(
      query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
      "flash_attention_forward_with_cache: Expected 4D inputs, got query.dim()=",
      query.dim(),
      " key.dim()=",
      key.dim(),
      " value.dim()=",
      value.dim());

  TORCH_CHECK(
      query.device() == key.device() && key.device() == value.device(),
      "flash_attention_forward_with_cache: query, key, and value must be on same device");

  // Call the existing flash attention forward
  // Note: This calls _scaled_dot_product_flash_attention_cpu which is already
  // optimized. We wrap it to add context caching capability.
  auto [output, logsumexp] =
      _scaled_dot_product_flash_attention_cpu(
          query, key, value, dropout_p, is_causal, attn_mask, scale);

  // Create context tuple containing query, key, value, logsumexp
  // These tensors are kept in GPU/CPU memory to avoid reloading during backward
  auto context = std::make_tuple(
      query.detach(),  // Detach to avoid tracking gradients for context storage
      key.detach(),
      value.detach(),
      logsumexp.detach());

  return std::make_tuple(output, logsumexp, context);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
flash_attention_backward_with_cache(
    const at::Tensor& grad_out,
    const at::Tensor& out,
    const at::Tensor& logsumexp,
    const std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>& context,
    double dropout_p,
    bool is_causal,
    const c10::optional<at::Tensor>& attn_mask,
    std::optional<double> scale) {

  // Extract cached tensors from context
  // These were saved during forward and are still in GPU/CPU memory
  auto [query, key, value, logsumexp_cached] = context;

  // Validate cache
  TORCH_CHECK(
      logsumexp_cached.sizes() == logsumexp.sizes(),
      "flash_attention_backward_with_cache: logsumexp size mismatch");

  // Call the existing flash attention backward with cached tensors
  // Since tensors are already in GPU/CPU memory, there's no reload overhead
  auto [grad_query, grad_key, grad_value] =
      _scaled_dot_product_flash_attention_cpu_backward(
          grad_out, query, key, value, out, logsumexp, dropout_p, is_causal, attn_mask, scale);

  return std::make_tuple(grad_query, grad_key, grad_value);
}

}  // namespace at::native
