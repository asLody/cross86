; Legacy SSSE3 pairwise integer coverage.
; Covers:
;   phaddw xmm, xmmm128
;   phaddd xmm, xmmm128
;   phaddsw xmm, xmmm128
;   pmaddubsw xmm, xmmm128
;   phsubw xmm, xmmm128
;   phsubd xmm, xmmm128
;   phsubsw xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  01 00 02 00 03 00 04 00 fb ff fa ff 07 00 08 00
0x10010010 =
  e8 03 30 f8 2c 01 90 01 9c ff c8 00 30 75 d0 8a
0x10010020 =
  64 00 00 00 ce ff ff ff 07 00 00 00 08 00 00 00
0x10010030 =
  01 00 00 00 02 00 00 00 e2 ff ff ff 28 00 00 00
0x10010040 =
  20 4e 20 4e d0 8a f0 d8 64 00 c8 00 9c ff 38 ff
0x10010050 =
  30 75 10 27 e0 b1 e0 b1 ff 7f 01 00 00 80 ff ff
0x10010060 =
  01 00 03 00 0a 00 f6 ff f4 01 e8 03 38 ff d4 fe
0x10010070 =
  0a 00 14 00 e2 ff 28 00 64 00 5a 00 9c ff ce ff
0x10010080 =
  05 00 00 00 08 00 00 00 f6 ff ff ff e2 ff ff ff
0x10010090 =
  e8 03 00 00 c8 00 00 00 9c ff ff ff 70 fe ff ff
0x100100a0 =
  d0 8a 10 27 20 4e e0 b1 ff 7f 00 80 30 f8 d0 07
0x100100b0 =
  30 75 f0 d8 00 83 e8 03 00 80 ff 7f d2 04 2e fb
0x100100c0 =
  7f 7f 7f 80 01 02 fd 04 05 fa f9 08 7f 7f 80 80
0x100100d0 =
  ff ff ff ff c8 02 ff 01 0a 14 1e 28 ff ff ff ff

[expect.mem]
0x10011000 =
  18 fc bc 02 64 00 00 00 03 00 07 00 f5 ff 0f 00
0x10011010 =
  03 00 00 00 0a 00 00 00 32 00 00 00 0f 00 00 00
0x10011020 =
  ff 7f 00 80 ff 7f 00 80 ff 7f 00 80 2c 01 d4 fe
0x10011030 =
  ff 7f 01 ff cc 00 07 fd ba ff 6e 00 ff 7f 00 80
0x10011040 =
  f6 ff ba ff 0a 00 ce ff fe ff 14 00 0c fe 64 00
0x10011050 =
  20 03 00 00 2c 01 00 00 fd ff ff ff 14 00 00 00
0x10011060 =
  ff 7f 00 80 00 80 a4 09 00 80 ff 7f ff 7f 60 f0
0x10011070 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x10]
phaddw xmm0, [rbx + 0x00]
movdqu [rdi + 0x000], xmm0

movdqu xmm1, [rbx + 0x30]
movdqu xmm2, [rbx + 0x20]
phaddd xmm1, xmm2
movdqu [rdi + 0x010], xmm1

movdqu xmm3, [rbx + 0x50]
phaddsw xmm3, [rbx + 0x40]
movdqu [rdi + 0x020], xmm3

movdqu xmm4, [rbx + 0x70]
movdqu xmm5, [rbx + 0x60]
phsubw xmm4, xmm5
movdqu [rdi + 0x040], xmm4

movdqu xmm6, [rbx + 0x90]
phsubd xmm6, [rbx + 0x80]
movdqu [rdi + 0x050], xmm6

movdqu xmm7, [rbx + 0xB0]
movdqu xmm8, [rbx + 0xA0]
phsubsw xmm7, xmm8
movdqu [rdi + 0x060], xmm7

movdqu xmm9, [rbx + 0xD0]
pmaddubsw xmm9, [rbx + 0xC0]
movdqu [rdi + 0x030], xmm9

pushfq
pop r14
xor r14, r15
mov [rdi + 0x070], r14
hlt
