; AVX VEX.256 lane-control instructions must #UD without AVX.

[expect.fault]
signal = sigill
trap = ud
error_code = 0
rip = 0

--------
vpshufd ymm0, [rax], 0x1b
hlt
