--------
roundps xmm0, xmm1, 0x00
roundps xmm2, [rax], 0x01
roundps xmm3, xmm1, 0x02
roundps xmm4, [rax], 0x03
roundps xmm5, xmm1, 0x04
roundpd xmm6, xmm7, 0x00
roundpd xmm8, [rax], 0x01
roundpd xmm9, xmm7, 0x02
roundpd xmm10, [rax], 0x03
roundpd xmm11, xmm7, 0x04
roundss xmm12, xmm13, 0x01
roundss xmm14, [rax], 0x04
roundsd xmm15, xmm1, 0x03
roundsd xmm2, [rax], 0x04
hlt
