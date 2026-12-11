; SHA256RNDS2 must #UD when the synthetic host profile lacks SHA support.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
sha256rnds2 xmm0, xmm1
hlt
