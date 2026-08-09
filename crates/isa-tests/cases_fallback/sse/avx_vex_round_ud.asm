; AVX VEX.128 round instructions must #UD when the synthetic host profile lacks AVX.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
vroundps xmm0, [rax], 3
hlt
