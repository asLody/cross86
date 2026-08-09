; Legacy SSE2 packed-integer compare / min-max / average coverage.
; Covers:
;   pcmpeqb/pcmpeqw/pcmpeqd xmm, xmmm128
;   pminub/pmaxub xmm, xmmm128
;   pavgb/pavgw xmm, xmmm128
;   pminsw/pmaxsw xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 11 22 33 44 55 66 77 88 99 aa bb cc dd ee ff
0x10010010 =
  00 10 22 30 44 50 67 77 89 99 aa bc cc de ee 00
0x10010020 =
  00 00 34 12 00 80 ff 7f cd ab 55 55 ff ff ff 00
0x10010030 =
  00 00 35 12 00 80 fe 7f cd ab 54 55 ff ff 00 01
0x10010040 =
  00 00 00 00 00 00 00 80 ff ff ff 7f 78 56 34 12
0x10010050 =
  00 00 00 00 ff ff ff 7f ff ff ff 7f 79 56 34 12
0x10010060 =
  00 ff 20 80 7f 01 10 f0 55 aa 33 cc 99 66 44 22
0x10010070 =
  10 7f 30 70 80 00 10 e0 44 bb 33 dd 88 77 55 11
0x10010080 =
  00 ff 20 80 7f 01 10 f0 55 aa 33 cc 99 66 44 22
0x10010090 =
  10 7f 30 70 80 00 10 e0 44 bb 33 dd 88 77 55 11
0x100100a0 =
  00 01 02 03 7f 80 fe ff 10 20 30 40 55 aa 11 ee
0x100100b0 =
  ff fe fd fc 80 7f 01 00 11 1f 31 3f 54 ab 22 dd
0x100100c0 =
  00 80 ff 7f fe ff 01 00 34 12 cc ed 00 40 00 c0
0x100100d0 =
  ff 7f 00 80 ff ff 02 00 34 02 00 f0 00 50 00 b0
0x100100e0 =
  00 80 ff 7f fe ff 01 00 34 12 cc ed 00 40 00 c0
0x100100f0 =
  ff 7f 00 80 ff ff 02 00 34 02 00 f0 00 50 00 b0
0x10010100 =
  00 00 01 00 ff 00 00 ff ff 7f 00 80 34 12 dc fe
0x10010110 =
  ff ff fe ff 00 01 ff 00 00 80 ff 7f 21 43 23 01

[expect.mem]
0x10011000 =
  ff 00 ff 00 ff 00 00 ff 00 ff ff 00 ff 00 ff 00
0x10011010 =
  ff ff 00 00 ff ff 00 00 ff ff 00 00 ff ff 00 00
0x10011020 =
  ff ff ff ff 00 00 00 00 ff ff ff ff 00 00 00 00
0x10011030 =
  00 7f 20 70 7f 00 10 e0 44 aa 33 cc 88 66 44 11
0x10011040 =
  10 ff 30 80 80 01 10 f0 55 bb 33 dd 99 77 55 22
0x10011050 =
  80 80 80 80 80 80 80 80 11 20 31 40 55 ab 1a e6
0x10011060 =
  00 80 00 80 fe ff 01 00 34 02 cc ed 00 40 00 b0
0x10011070 =
  ff 7f ff 7f ff ff 02 00 34 12 00 f0 00 50 00 c0
0x10011080 =
  00 80 00 80 00 01 00 80 00 80 00 80 ab 2a 00 80
0x10011090 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x000]
pcmpeqb xmm0, [rbx + 0x010]
movdqu [rdi + 0x000], xmm0

movdqu xmm1, [rbx + 0x020]
pcmpeqw xmm1, [rbx + 0x030]
movdqu [rdi + 0x010], xmm1

movdqu xmm2, [rbx + 0x040]
pcmpeqd xmm2, [rbx + 0x050]
movdqu [rdi + 0x020], xmm2

movdqu xmm3, [rbx + 0x060]
pminub xmm3, [rbx + 0x070]
movdqu [rdi + 0x030], xmm3

movdqu xmm4, [rbx + 0x080]
pmaxub xmm4, [rbx + 0x090]
movdqu [rdi + 0x040], xmm4

movdqu xmm5, [rbx + 0x0a0]
pavgb xmm5, [rbx + 0x0b0]
movdqu [rdi + 0x050], xmm5

movdqu xmm6, [rbx + 0x0c0]
pminsw xmm6, [rbx + 0x0d0]
movdqu [rdi + 0x060], xmm6

movdqu xmm7, [rbx + 0x0e0]
pmaxsw xmm7, [rbx + 0x0f0]
movdqu [rdi + 0x070], xmm7

movdqu xmm8, [rbx + 0x100]
pavgw xmm8, [rbx + 0x110]
movdqu [rdi + 0x080], xmm8

pushfq
pop r14
xor r14, r15
mov [rdi + 0x090], r14
hlt
