; SHA1RNDS4 must #UD when the synthetic host profile lacks SHA support.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
sha1rnds4 xmm0, xmm1, 0
hlt
