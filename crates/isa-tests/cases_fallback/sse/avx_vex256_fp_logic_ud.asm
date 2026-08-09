; AVX VEX.256 fp/logic instructions must #UD without AVX.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
vaddps ymm0, ymm1, ymm2
hlt
