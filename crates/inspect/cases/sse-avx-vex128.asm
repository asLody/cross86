features = AVX

--------
vandps xmm0, xmm1, xmm2
vandpd xmm3, xmm4, [rax]
vandnps xmm5, xmm6, xmm7
vandnpd xmm8, xmm9, [rax]
vorps xmm10, xmm11, xmm12
vorpd xmm13, xmm14, [rax]
vxorps xmm15, xmm1, [rax]
vxorpd xmm2, xmm3, xmm4
vmovmskps eax, xmm5
vmovmskps rax, xmm6
vmovmskpd ecx, xmm7
vmovmskpd rdx, xmm8
vsqrtps xmm0, [rax]
vsqrtpd xmm1, xmm2
vsqrtss xmm3, xmm4, [rax]
vsqrtsd xmm5, xmm6, xmm7
vrsqrtps xmm8, [rax]
vrsqrtss xmm9, xmm10, xmm11
vrcpps xmm12, xmm13
vrcpss xmm14, xmm15, [rax]
vaddsubpd xmm0, xmm1, xmm2
vaddsubps xmm3, xmm4, [rax]
vhaddpd xmm5, xmm6, xmm7
vhaddps xmm8, xmm9, [rax]
vhsubpd xmm10, xmm11, xmm12
vhsubps xmm13, xmm14, [rax]
vunpcklps xmm0, xmm1, xmm2
vunpcklpd xmm3, xmm4, [rax]
vunpckhps xmm5, xmm6, xmm7
vunpckhpd xmm8, xmm9, [rax]
vshufps xmm10, xmm11, xmm12, 0x1b
vshufpd xmm13, xmm14, [rax], 0x2
vpshufd xmm0, xmm1, 0x1b
vpshufhw xmm2, [rax], 0xb1
vpshuflw xmm3, xmm4, 0x4e
vblendps xmm5, xmm6, xmm7, 0xa
vblendpd xmm8, xmm9, [rax], 0x1
vpermilps xmm10, xmm11, xmm12
vpermilpd xmm13, xmm14, [rax]
vpermilps xmm15, [rax], 0x93
vpermilpd xmm1, xmm2, 0x1
vaddps xmm8, xmm9, [rax]
vaddpd xmm10, xmm11, xmm12
vaddss xmm13, xmm14, [rax]
vaddsd xmm15, xmm1, xmm2
vmulps xmm3, xmm4, xmm5
vmulpd xmm6, xmm7, [rax]
vmulss xmm8, xmm9, xmm10
vmulsd xmm11, xmm12, [rax]
vsubps xmm13, xmm14, xmm15
vsubpd xmm0, xmm1, [rax]
vsubss xmm2, xmm3, xmm4
vsubsd xmm5, xmm6, [rax]
vdivps xmm0, xmm1, xmm2
vdivpd xmm3, xmm4, [rax]
vdivss xmm5, xmm6, xmm7
vdivsd xmm8, xmm9, [rax]
vminps xmm10, xmm11, xmm12
vminpd xmm13, xmm14, [rax]
vminss xmm15, xmm1, xmm2
vminsd xmm3, xmm4, [rax]
vmaxps xmm5, xmm6, xmm7
vmaxpd xmm8, xmm9, [rax]
vmaxss xmm10, xmm11, xmm12
vmaxsd xmm13, xmm14, [rax]
vcvtps2pd xmm15, [rax]
vcvtpd2ps xmm0, xmm1
vcvtdq2ps xmm2, [rax]
vcvtdq2pd xmm3, xmm4
vcvtps2dq xmm5, [rax]
vcvttps2dq xmm6, xmm7
vcvtss2sd xmm8, xmm9, [rax]
vcvtsd2ss xmm10, xmm11, xmm12
vcvtsi2ss xmm13, xmm14, eax
vcvtsi2sd xmm15, xmm1, rax
vcvtss2si eax, [rax]
vcvttsd2si rax, xmm2
vcvtss2si ecx, xmm3
vcvtsd2si rdx, [rax]
vroundps xmm4, [rax], 3
vroundpd xmm5, xmm6, 2
vroundss xmm7, xmm8, [rax], 1
vroundsd xmm9, xmm10, xmm11, 0
vucomiss xmm7, [rax]
vucomisd xmm8, xmm9
vcomiss xmm10, xmm11
vcomisd xmm12, [rax]
hlt
