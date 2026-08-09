; Legacy SSE4.1 immediate blend coverage.
; Covers:
;   blendps xmm, xmmm128, imm8
;   blendpd xmm, xmmm128, imm8

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10012000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  11 11 11 11 22 22 22 22 33 33 33 33 44 44 44 44
0x10010010 =
  aa aa aa aa bb bb bb bb cc cc cc cc dd dd dd dd
0x10010020 =
  11 11 11 11 11 11 11 11 22 22 22 22 22 22 22 22
0x10010030 =
  aa aa aa aa aa aa aa aa bb bb bb bb bb bb bb bb

[expect.mem]
0x10012000 =
  aa aa aa aa 22 22 22 22 cc cc cc cc 44 44 44 44
0x10012010 =
  11 11 11 11 bb bb bb bb 33 33 33 33 dd dd dd dd
0x10012020 =
  aa aa aa aa bb bb bb bb 33 33 33 33 44 44 44 44
0x10012030 =
  11 11 11 11 22 22 22 22 cc cc cc cc dd dd dd dd
0x10012040 =
  11 11 11 11 22 22 22 22 33 33 33 33 44 44 44 44
0x10012050 =
  aa aa aa aa bb bb bb bb cc cc cc cc dd dd dd dd
0x10012060 =
  aa aa aa aa aa aa aa aa 22 22 22 22 22 22 22 22
0x10012070 =
  11 11 11 11 11 11 11 11 bb bb bb bb bb bb bb bb
0x10012080 =
  aa aa aa aa aa aa aa aa bb bb bb bb bb bb bb bb
0x10012090 =
  11 11 11 11 11 11 11 11 22 22 22 22 22 22 22 22

--------
movdqu xmm0, [rbx + 0x000]
movdqu xmm1, [rbx + 0x010]
blendps xmm0, xmm1, 0x05
movdqu [rdi + 0x000], xmm0

movdqu xmm2, [rbx + 0x000]
blendps xmm2, [rbx + 0x010], 0x0A
movdqu [rdi + 0x010], xmm2

movdqu xmm3, [rbx + 0x000]
blendps xmm3, xmm1, 0x03
movdqu [rdi + 0x020], xmm3

movdqu xmm4, [rbx + 0x000]
blendps xmm4, [rbx + 0x010], 0x0C
movdqu [rdi + 0x030], xmm4

movdqu xmm5, [rbx + 0x000]
blendps xmm5, [rbx + 0x010], 0x00
movdqu [rdi + 0x040], xmm5

movdqu xmm6, [rbx + 0x000]
blendps xmm6, xmm1, 0x0F
movdqu [rdi + 0x050], xmm6

movdqu xmm7, [rbx + 0x020]
movdqu xmm8, [rbx + 0x030]
blendpd xmm7, xmm8, 0x01
movdqu [rdi + 0x060], xmm7

movdqu xmm9, [rbx + 0x020]
blendpd xmm9, [rbx + 0x030], 0x02
movdqu [rdi + 0x070], xmm9

movdqu xmm10, [rbx + 0x020]
blendpd xmm10, xmm8, 0x03
movdqu [rdi + 0x080], xmm10

movdqu xmm11, [rbx + 0x020]
blendpd xmm11, [rbx + 0x030], 0x00
movdqu [rdi + 0x090], xmm11
hlt
