#include <optional>

#include <Python.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

Tensor ggml_dequantize(Tensor W, int64_t type, int64_t m, int64_t n,
                       std::optional<ScalarType> dtype);
Tensor ggml_mul_mat_vec_a8(Tensor W, Tensor X, int64_t type, int64_t row);
Tensor ggml_mul_mat_a8(Tensor W, Tensor X, int64_t type, int64_t row);
Tensor ggml_moe_a8(Tensor X, Tensor W, Tensor sorted_token_ids,
                   Tensor expert_ids, Tensor num_tokens_post_padded,
                   int64_t type, int64_t row, int64_t top_k, int64_t tokens);
Tensor ggml_moe_a8_vec(Tensor X, Tensor W, Tensor topk_ids, int64_t top_k,
                       int64_t type, int64_t row, int64_t tokens);
int64_t ggml_moe_get_block_size(int64_t type);
bool ggml_moe_mma_supported(int64_t type);
Tensor ggml_moe_mma_route(Tensor topk_ids, int64_t num_experts);
Tensor ggml_moe_mma(Tensor X, Tensor W, Tensor route, int64_t type,
                    int64_t top_k, int64_t mmq_x, int64_t input);
Tensor ggml_moe_weighted_sum(Tensor Y, Tensor topk_weights, ScalarType dtype);
// W8A8 prefill GEMM (csrc/gguf/w8a8/op.cu).
Tensor ggml_mul_mat_w8a8(Tensor W, Tensor X, int64_t type, int64_t row,
                         int64_t group);
bool w8a8_supported(int64_t type, int64_t row, int64_t col, int64_t group);
void w8a8_quantize_act(Tensor X, Tensor aq, Tensor sa, int64_t group);
void w8a8_requant_weight(Tensor W, Tensor bq, Tensor sb, int64_t type,
                         int64_t group);
void w8a8_gemm(Tensor aq, Tensor sa, Tensor bq, Tensor sb, Tensor Y,
               int64_t group);

STABLE_TORCH_LIBRARY(_C_gguf, ops) {
  ops.def(
      "ggml_dequantize(Tensor W, int type, SymInt m, SymInt n, ScalarType? "
      "dtype) -> Tensor");
  ops.def(
      "ggml_mul_mat_vec_a8(Tensor W, Tensor X, int type, SymInt row) "
      "-> Tensor");
  ops.def(
      "ggml_mul_mat_a8(Tensor W, Tensor X, int type, SymInt row) -> Tensor");
  ops.def(
      "ggml_moe_a8(Tensor X, Tensor W, "
      "Tensor sorted_token_ids, Tensor expert_ids, Tensor "
      "num_tokens_post_padded, "
      "int type, SymInt row, SymInt top_k, SymInt tokens) -> Tensor");
  ops.def(
      "ggml_moe_a8_vec(Tensor X, Tensor W, "
      "Tensor topk_ids, int top_k, "
      "int type, SymInt row, SymInt tokens) -> Tensor");
  ops.def("ggml_moe_get_block_size(int type) -> int");
  ops.def("ggml_moe_mma_supported(int type) -> bool");
  ops.def("ggml_moe_mma_route(Tensor topk_ids, int num_experts) -> Tensor");
  ops.def(
      "ggml_moe_mma(Tensor X, Tensor W, Tensor route, int type, int top_k, "
      "int mmq_x=0, int input=0) -> Tensor");
  ops.def(
      "ggml_moe_weighted_sum(Tensor Y, Tensor topk_weights, ScalarType dtype) "
      "-> Tensor");
  ops.def(
      "ggml_mul_mat_w8a8(Tensor W, Tensor X, int type, SymInt row, int group) "
      "-> Tensor");
  ops.def("w8a8_supported(int type, SymInt row, SymInt col, int group) -> bool");
  ops.def(
      "w8a8_quantize_act(Tensor X, Tensor(a!) aq, Tensor(b!) sa, int group) "
      "-> ()");
  ops.def(
      "w8a8_requant_weight(Tensor W, Tensor(a!) bq, Tensor(b!) sb, int type, "
      "int group) -> ()");
  ops.def(
      "w8a8_gemm(Tensor aq, Tensor sa, Tensor bq, Tensor sb, Tensor(a!) Y, "
      "int group) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_gguf, CUDA, ops) {
  ops.impl("ggml_dequantize", TORCH_BOX(&ggml_dequantize));
  ops.impl("ggml_mul_mat_vec_a8", TORCH_BOX(&ggml_mul_mat_vec_a8));
  ops.impl("ggml_mul_mat_a8", TORCH_BOX(&ggml_mul_mat_a8));
  ops.impl("ggml_moe_a8", TORCH_BOX(&ggml_moe_a8));
  ops.impl("ggml_moe_a8_vec", TORCH_BOX(&ggml_moe_a8_vec));
  ops.impl("ggml_moe_mma_route", TORCH_BOX(&ggml_moe_mma_route));
  ops.impl("ggml_moe_mma", TORCH_BOX(&ggml_moe_mma));
  ops.impl("ggml_moe_weighted_sum", TORCH_BOX(&ggml_moe_weighted_sum));
  ops.impl("ggml_mul_mat_w8a8", TORCH_BOX(&ggml_mul_mat_w8a8));
  ops.impl("w8a8_quantize_act", TORCH_BOX(&w8a8_quantize_act));
  ops.impl("w8a8_requant_weight", TORCH_BOX(&w8a8_requant_weight));
  ops.impl("w8a8_gemm", TORCH_BOX(&w8a8_gemm));
}

STABLE_TORCH_LIBRARY_IMPL(_C_gguf, CompositeExplicitAutograd, ops) {
  ops.impl("ggml_moe_get_block_size", TORCH_BOX(&ggml_moe_get_block_size));
  ops.impl("ggml_moe_mma_supported", TORCH_BOX(&ggml_moe_mma_supported));
  ops.impl("w8a8_supported", TORCH_BOX(&w8a8_supported));
}

static struct PyModuleDef _module_def = {
    PyModuleDef_HEAD_INIT, "_C_gguf", nullptr, -1, nullptr,
};

extern "C" PyObject* PyInit__C_gguf(void) {
  return PyModule_Create(&_module_def);
}
