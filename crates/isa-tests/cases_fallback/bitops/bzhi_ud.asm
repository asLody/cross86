; BZHI must #UD when the synthetic host profile lacks BMI2 support.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
bzhi eax, ecx, edx
hlt
