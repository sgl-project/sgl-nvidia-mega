pfm2dg-6715cb102df373bc: DeepGEMM impls headers (sgl-deep-gemm 0.2.9; same version in the 1119 and 1207 images).
Not Python: the prefill roles bind-mount this impls/ directory over
/opt/sglang/lib/python3.12/site-packages/deep_gemm/include/deep_gemm/impls (as the handoff did). pfm2dg_eng only logs.
