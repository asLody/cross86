--------
addps xmm0, xmm1
addpd xmm2, [rax]
subps xmm3, [rax]
subpd xmm4, xmm5
mulps xmm6, xmm7
mulpd xmm8, [rax]
divps xmm9, [rax]
divpd xmm10, xmm11
sqrtps xmm12, [rax]
sqrtpd xmm13, xmm14
addss xmm14, [rax]
subss xmm14, xmm15
mulss xmm14, [rax]
divss xmm14, xmm15
sqrtss xmm14, [rax]
addsd xmm15, [rax]
subsd xmm15, xmm1
mulsd xmm15, [rax]
divsd xmm15, xmm1
sqrtsd xmm15, [rax]
cvtss2sd xmm15, xmm0
cvtsd2ss xmm14, [rax]
hlt
