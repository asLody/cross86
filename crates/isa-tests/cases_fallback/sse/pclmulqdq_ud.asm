; PCLMULQDQ must #UD when the synthetic host profile lacks carry-less multiply support.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
pclmulqdq xmm0, xmm1, 0
hlt
