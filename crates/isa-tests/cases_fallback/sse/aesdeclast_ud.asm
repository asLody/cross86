; AESDECLAST must #UD when the synthetic host profile lacks AES support.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
aesdeclast xmm0, xmm1
hlt
