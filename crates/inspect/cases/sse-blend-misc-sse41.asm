--------
blendps xmm0, xmm1, 0x00
blendps xmm0, xmm1, 0x03
blendps xmm0, xmm1, 0x05
blendps xmm0, [rax], 0x0A
blendps xmm0, xmm1, 0x0C
blendps xmm0, [rax], 0x0F
blendpd xmm2, xmm3, 0x00
blendpd xmm2, xmm3, 0x01
blendpd xmm2, [rax], 0x02
blendpd xmm2, xmm3, 0x03
hlt
