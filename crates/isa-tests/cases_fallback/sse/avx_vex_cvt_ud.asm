; AVX VEX.128 conversion instructions must #UD when the synthetic host profile lacks AVX.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
vcvtps2dq xmm0, [rax]
hlt
