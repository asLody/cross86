; BLSI must #UD when the synthetic host profile lacks BMI1 support.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
blsi eax, ecx
hlt
