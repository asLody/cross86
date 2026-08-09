; AVX VEX.128 lane-control instructions must #UD when the synthetic host profile lacks AVX.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
vpshufd xmm0, xmm1, 0x1b
hlt
