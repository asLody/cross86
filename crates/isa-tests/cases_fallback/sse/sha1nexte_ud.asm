; SHA1NEXTE must #UD when the synthetic host profile lacks SHA support.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
sha1nexte xmm0, xmm1
hlt
