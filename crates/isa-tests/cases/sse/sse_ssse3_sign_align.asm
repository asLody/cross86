; Legacy SSSE3 sign/align coverage.
; Covers:
;   psignb xmm, xmmm128
;   psignw xmm, xmmm128
;   psignd xmm, xmmm128
;   palignr xmm, xmmm128, imm8

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  01 ff 00 ff fd 00 04 fb 00 06 f9 00 08 f7 00 f6
0x10010010 =
  01 fe 7f 80 05 fa 07 f8 09 f6 0b f4 0d f2 0f f0
0x10010020 =
  01 00 ff ff 00 00 ff ff fe ff 00 00 03 00 fc ff
0x10010030 =
  e8 03 30 f8 ff 7f 00 80 7b 00 38 fe 15 03 00 fc
0x10010040 =
  ff ff ff ff 00 00 00 00 01 00 00 00 fe ff ff ff
0x10010050 =
  a0 86 01 00 c0 f2 fc ff ff ff ff 7f 00 00 00 80
0x10010060 =
  a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af
0x10010070 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
0x10010080 =
  10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f

[expect.mem]
0x10011000 =
  01 02 00 80 fb 00 07 08 00 f6 f5 00 0d 0e 00 10
0x10011010 =
  e8 03 d0 07 00 00 00 80 85 ff 00 00 15 03 00 04
0x10011020 =
  60 79 fe ff 00 00 00 00 ff ff ff 7f 00 00 00 80
0x10011030 =
  a5 a6 a7 a8 a9 aa ab ac ad ae af 00 01 02 03 04
0x10011040 =
  14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 00 00 00 00
0x10011050 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10011060 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x10]
psignb xmm0, [rbx + 0x00]
movdqu [rdi + 0x000], xmm0

movdqu xmm1, [rbx + 0x30]
psignw xmm1, [rbx + 0x20]
movdqu [rdi + 0x010], xmm1

movdqu xmm2, [rbx + 0x50]
psignd xmm2, [rbx + 0x40]
movdqu [rdi + 0x020], xmm2

movdqu xmm3, [rbx + 0x70]
palignr xmm3, [rbx + 0x60], 5
movdqu [rdi + 0x030], xmm3

movdqu xmm4, [rbx + 0x80]
palignr xmm4, xmm3, 20
movdqu [rdi + 0x040], xmm4

movdqu xmm5, [rbx + 0x70]
movdqu xmm6, [rbx + 0x60]
palignr xmm5, xmm6, 40
movdqu [rdi + 0x050], xmm5

pushfq
pop r14
xor r14, r15
mov [rdi + 0x060], r14
hlt
