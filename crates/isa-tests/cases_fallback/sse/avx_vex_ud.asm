; AVX VEX.128 instructions must #UD when the synthetic host profile lacks AVX.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
vaddps xmm0, xmm1, xmm2
hlt
