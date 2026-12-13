"""DRAFT-3 vendored copy of TensorRT-LLM's sm_103__tep drafter ops (github mamingyuan-nv/TensorRT-LLM-muse-spark
@ minma/muse-spark-gb300-dep-1130 8bd9379d, models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_103__tep/ops,
Apache-2.0): gemm/{splitk_gemm, batch_splitk_gemm, fixed_low_m_gemm, conv_coef_gemm, gate_up_silu_gemm},
spec/dflash2_block_conv, allreduce/drafter_hop (bf16 helpers only), _op (catalog/_op.py). Only the tensorrt_llm imports
are rewritten (to ._op / ._trtstub); every kernel body is byte-identical to the branch (md5 == TRTK-1's staged src)."""
