features = AVX

--------
vandps ymm0, ymm1, ymm2
vandpd ymm3, ymm4, [rax]
vandnps ymm5, ymm6, ymm7
vandnpd ymm8, ymm9, [rax]
vorps ymm10, ymm11, ymm12
vorpd ymm13, ymm14, [rax]
vxorps ymm15, ymm1, [rax]
vxorpd ymm2, ymm3, ymm4
vsqrtps ymm0, [rax]
vsqrtpd ymm1, ymm2
vrsqrtps ymm3, [rax]
vrcpps ymm4, ymm5
vaddps ymm6, ymm7, [rax]
vaddpd ymm8, ymm9, ymm10
vmulps ymm11, ymm12, ymm13
vmulpd ymm14, ymm15, [rax]
vsubps ymm0, ymm1, ymm2
vsubpd ymm3, ymm4, [rax]
vdivps ymm5, ymm6, ymm7
vdivpd ymm8, ymm9, [rax]
vminps ymm10, ymm11, ymm12
vminpd ymm13, ymm14, [rax]
vmaxps ymm15, ymm1, ymm2
vmaxpd ymm3, ymm4, [rax]
vshufps ymm0, ymm1, ymm2, 0x1b
vshufps ymm3, ymm4, [rax], 0x4e
vcvtdq2ps ymm5, [rax]
vcvtps2dq ymm6, ymm7
vcvttps2dq ymm8, [rax]
vroundps ymm9, [rax], 3
vroundpd ymm10, ymm11, 2
vpshufd ymm12, ymm13, 0x1b
vpshufhw ymm14, [rax], 0xb1
vpshuflw ymm15, ymm1, 0x4e
vblendps ymm2, ymm3, ymm4, 0xaa
vblendpd ymm5, ymm6, [rax], 0x5
vpermilps ymm7, ymm8, ymm9
vpermilpd ymm10, ymm11, [rax]
vpermilps ymm12, [rax], 0x93
vpermilpd ymm13, ymm14, 0x9
hlt
