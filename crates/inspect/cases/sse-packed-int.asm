--------
packsswb xmm0, xmm1
packuswb xmm2, [rax]
packssdw xmm3, xmm4
pcmpgtb xmm5, xmm6
pcmpgtw xmm7, [rax]
pcmpgtd xmm8, xmm9
pcmpeqb xmm10, [rax]
pcmpeqw xmm11, xmm12
pcmpeqd xmm13, [rax]
pcmpeqq xmm14, xmm15
pminub xmm0, xmm1
pmaxub xmm2, [rax]
pavgb xmm3, xmm4
pavgw xmm5, [rax]
pminsw xmm6, xmm7
pmaxsw xmm8, [rax]
pmullw xmm0, xmm1
pmulhuw xmm2, [rax]
pmulhw xmm3, xmm4
pmaddwd xmm5, xmm6
psadbw xmm7, [rax]
packusdw xmm9, xmm10
psubusb xmm11, xmm12
psubusw xmm13, [rax]
paddusb xmm14, xmm15
paddusw xmm0, [rax]
psubsb xmm1, xmm2
psubsw xmm3, [rax]
paddsb xmm4, xmm5
paddsw xmm6, [rax]
psrlw xmm7, 4
psraw xmm8, 20
psllw xmm9, 15
psrld xmm10, 8
psrad xmm11, 40
pslld xmm12, 31
psrlq xmm13, 65
psllq xmm14, 7
psrlw xmm0, xmm1
psraw xmm2, [rax]
psllw xmm3, xmm4
psrld xmm5, [rax]
psrad xmm6, xmm7
pslld xmm8, [rax]
psrlq xmm9, xmm10
psllq xmm11, [rax]
paddq xmm12, xmm13
psubq xmm14, [rax]
pshufd xmm0, xmm1, 0x1b
pshufd xmm0, xmm1, 0x4e
pshufd xmm0, xmm1, 0xb1
pmovmskb eax, xmm8
pmovmskb r9d, xmm10
hlt
