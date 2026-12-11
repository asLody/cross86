; Legacy SSE2 packed-integer compare / pack / saturating arithmetic / immediate shift coverage.
; Covers:
;   pcmpgtb/pcmpgtw/pcmpgtd xmm, xmmm128
;   packsswb/packuswb/packssdw/packusdw xmm, xmmm128
;   psubusb/psubusw/paddusb/paddusw xmm, xmmm128
;   psubsb/psubsw/paddsb/paddsw xmm, xmmm128
;   paddq/psubq xmm, xmmm128
;   psrlw/psraw/psllw/psrld/psrad/pslld/psrlq/psllq xmm, imm8 / xmmm128
;   pcmpeqq xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  80 7f ff 00 01 fe 10 f0 20 21 22 23 7e 81 40 c0
0x10010010 =
  7f 80 fe ff 01 fd 20 f0 10 22 21 24 7f 80 41 bf
0x10010020 =
  00 80 ff 7f ff ff 00 00 01 00 fe ff 34 12 00 c0
0x10010030 =
  ff 7f 00 80 fe ff ff ff 01 00 fd ff 35 12 ff bf
0x10010040 =
  00 00 00 80 ff ff ff 7f ff ff ff ff 78 56 34 12
0x10010050 =
  ff ff ff 7f 00 00 00 80 fe ff ff ff 79 56 34 12
0x10010060 =
  7f ff 80 ff ff ff 00 00 01 00 7f 00 80 00 ff 00
0x10010070 =
  00 80 0c fe 2a 00 2c 01 e8 03 d6 ff ff 7f 18 fc
0x10010080 =
  ff ff 00 00 01 00 ff 00 00 01 2c 01 80 ff 7f 00
0x10010090 =
  00 80 0c fe 2a 00 2c 01 e8 03 d6 ff ff 7f 80 00
0x100100a0 =
  ff 7f ff ff 00 80 ff ff ff ff ff ff 34 12 00 00
0x100100b0 =
  ff 7f 00 00 00 80 00 00 40 9c 00 00 c0 63 ff ff
0x100100c0 =
  ff ff ff ff 00 00 00 00 ff ff 00 00 70 11 01 00
0x100100d0 =
  85 ff ff ff 01 00 00 00 00 80 00 00 40 e2 01 00
0x100100e0 =
  88 77 66 55 44 33 22 11 ff ee dd cc bb aa 99 88
0x100100f0 =
  88 77 66 55 44 33 22 11 ef cd ab 89 67 45 23 01
0x10010100 =
  fa 01 80 00 c8 32 ff 64 0a f0 7f 82 3c 00 5a ff
0x10010110 =
  0a 02 7f 01 64 fa 01 c8 fa 1e 81 c8 d2 01 b4 02
0x10010120 =
  80 7f ff 01 40 c0 90 70 05 fb 32 ce aa 55 81 7e
0x10010130 =
  80 01 fe 7f 50 c0 80 20 7f 85 50 b0 80 b0 ff 02
0x10010140 =
  fa ff 01 00 00 80 00 00 40 9c f4 01 ff ff e8 03
0x10010150 =
  0a 00 02 00 ff 7f 01 00 30 75 e8 fd 01 00 e8 fd
0x10010160 =
  00 80 ff 7f ff ff 01 00 00 40 00 c0 d0 8a 30 75
0x10010170 =
  ff ff 01 00 fe ff ff 7f 20 4e e0 b1 f0 d8 10 27
0x10010180 =
  01 80 ff 7f f0 00 0f f0 34 12 dc fe aa aa 55 55
0x10010190 =
  01 00 00 80 ff ff ff 7f 78 56 34 12 98 ba dc fe
0x100101a0 =
  01 00 00 00 00 00 00 80 ff ff ff ff ff ff ff 7f
0x100101b0 =
  04 00 00 00 00 00 00 00 88 99 aa bb cc dd ee ff
0x100101c0 =
  14 00 00 00 00 00 00 00 10 20 30 40 50 60 70 80
0x100101d0 =
  0f 00 00 00 00 00 00 00 01 23 45 67 89 ab cd ef
0x100101e0 =
  08 00 00 00 00 00 00 00 ff ee dd cc bb aa 99 88
0x100101f0 =
  28 00 00 00 00 00 00 00 78 56 34 12 ef cd ab 90
0x10010200 =
  1f 00 00 00 00 00 00 00 11 22 33 44 55 66 77 88
0x10010210 =
  41 00 00 00 00 00 00 00 99 88 77 66 55 44 33 22
0x10010220 =
  07 00 00 00 00 00 00 00 aa bb cc dd ee ff 00 11

[expect.mem]
0x10011000 =
  00 ff ff ff 00 ff 00 00 ff 00 ff 00 00 ff 00 ff
0x10011010 =
  00 00 ff ff ff ff ff ff 00 00 ff ff 00 00 ff ff
0x10011020 =
  00 00 00 00 ff ff ff ff ff ff ff ff 00 00 00 00
0x10011030 =
  80 80 ff 00 01 7f 7f 7f 80 80 2a 7f 7f d6 7f 80
0x10011040 =
  00 00 01 ff ff ff 00 7f 00 00 2a ff ff 00 ff 80
0x10011050 =
  00 80 00 80 ff ff 34 12 ff 7f ff 7f ff 7f 00 80
0x10011060 = u64:0x0000000000000000
0x10011070 =
  00 00 00 00 ff ff ff ff 00 00 01 00 00 80 ff ff
0x10011080 =
  ff ff ff ff ff ff ff ff 00 00 00 00 00 00 00 00
0x10011090 =
  f0 00 01 00 64 00 fe 00 00 d2 00 00 00 00 00 fd
0x100110a0 =
  ff 03 ff 01 ff ff ff ff ff ff ff ff ff 01 ff ff
0x100110b0 =
  00 7e 01 82 f0 00 10 50 86 76 e2 1e 2a 7f 82 7c
0x100110c0 =
  80 7f fd 7f 7f 80 80 7f 7f 80 7f 80 80 05 80 7f
0x100110d0 =
  f0 ff 00 00 01 00 00 00 10 27 00 00 fe ff 00 00
0x100110e0 =
  ff ff 03 00 ff ff 01 00 ff ff dc ff ff ff ff ff
0x100110f0 =
  01 80 fe 7f 01 00 02 80 e0 f1 20 0e e0 b1 20 4e
0x10011100 =
  00 80 ff 7f fd ff ff 7f ff 7f 00 80 00 80 ff 7f
0x10011110 =
  00 08 ff 07 0f 00 00 0f 23 01 ed 0f aa 0a 55 05
0x10011120 =
  ff ff 00 00 00 00 ff ff 00 00 ff ff ff ff 00 00
0x10011130 =
  00 80 00 80 00 00 00 80 00 00 00 00 00 00 00 80
0x10011140 =
  00 00 80 00 ff ff 7f 00 56 34 12 00 ba dc fe 00
0x10011150 =
  ff ff ff ff 00 00 00 00 00 00 00 00 ff ff ff ff
0x10011160 =
  00 00 00 80 00 00 00 80 00 00 00 00 00 00 00 00
0x10011170 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10011180 =
  80 00 00 00 00 00 00 00 80 ff ff ff ff ff ff ff
0x10011190 =
  00 08 ff 07 0f 00 00 0f 23 01 ed 0f aa 0a 55 05
0x100111a0 =
  ff ff 00 00 00 00 ff ff 00 00 ff ff ff ff 00 00
0x100111b0 =
  00 80 00 80 00 00 00 80 00 00 00 00 00 00 00 80
0x100111c0 =
  00 00 80 00 ff ff 7f 00 56 34 12 00 ba dc fe 00
0x100111d0 =
  ff ff ff ff 00 00 00 00 00 00 00 00 ff ff ff ff
0x100111e0 =
  00 00 00 80 00 00 00 80 00 00 00 00 00 00 00 00
0x100111f0 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10011200 =
  80 00 00 00 00 00 00 00 80 ff ff ff ff ff ff ff
0x10011210 =
  10 ef cc aa 88 66 44 22 ee bc 89 56 23 f0 bc 89
0x10011220 =
  00 00 00 00 00 00 00 00 f0 de cd bc ab 9a 89 78

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x00]
pcmpgtb xmm0, [rbx + 0x10]
movdqu [rdi + 0x000], xmm0

movdqu xmm1, [rbx + 0x20]
pcmpgtw xmm1, [rbx + 0x30]
movdqu [rdi + 0x010], xmm1

movdqu xmm2, [rbx + 0x40]
pcmpgtd xmm2, [rbx + 0x50]
movdqu [rdi + 0x020], xmm2

movdqu xmm3, [rbx + 0x60]
packsswb xmm3, [rbx + 0x70]
movdqu [rdi + 0x030], xmm3

movdqu xmm4, [rbx + 0x80]
packuswb xmm4, [rbx + 0x90]
movdqu [rdi + 0x040], xmm4

movdqu xmm5, [rbx + 0xA0]
packssdw xmm5, [rbx + 0xB0]
movdqu [rdi + 0x050], xmm5

movdqu xmm6, [rbx + 0xC0]
packusdw xmm6, [rbx + 0xD0]
movdqu [rdi + 0x070], xmm6

movdqu xmm7, [rbx + 0xE0]
pcmpeqq xmm7, [rbx + 0xF0]
movdqu [rdi + 0x080], xmm7

movdqu xmm8, [rbx + 0x100]
psubusb xmm8, [rbx + 0x110]
movdqu [rdi + 0x090], xmm8

movdqu xmm9, [rbx + 0x100]
paddusb xmm9, [rbx + 0x110]
movdqu [rdi + 0x0A0], xmm9

movdqu xmm10, [rbx + 0x120]
psubsb xmm10, [rbx + 0x130]
movdqu [rdi + 0x0B0], xmm10

movdqu xmm11, [rbx + 0x120]
paddsb xmm11, [rbx + 0x130]
movdqu [rdi + 0x0C0], xmm11

movdqu xmm12, [rbx + 0x140]
psubusw xmm12, [rbx + 0x150]
movdqu [rdi + 0x0D0], xmm12

movdqu xmm13, [rbx + 0x140]
paddusw xmm13, [rbx + 0x150]
movdqu [rdi + 0x0E0], xmm13

movdqu xmm14, [rbx + 0x160]
psubsw xmm14, [rbx + 0x170]
movdqu [rdi + 0x0F0], xmm14

movdqu xmm15, [rbx + 0x160]
paddsw xmm15, [rbx + 0x170]
movdqu [rdi + 0x100], xmm15

movdqu xmm0, [rbx + 0x180]
psrlw xmm0, 4
movdqu [rdi + 0x110], xmm0

movdqu xmm1, [rbx + 0x180]
psraw xmm1, 20
movdqu [rdi + 0x120], xmm1

movdqu xmm2, [rbx + 0x180]
psllw xmm2, 15
movdqu [rdi + 0x130], xmm2

movdqu xmm3, [rbx + 0x190]
psrld xmm3, 8
movdqu [rdi + 0x140], xmm3

movdqu xmm4, [rbx + 0x190]
psrad xmm4, 40
movdqu [rdi + 0x150], xmm4

movdqu xmm5, [rbx + 0x190]
pslld xmm5, 31
movdqu [rdi + 0x160], xmm5

movdqu xmm6, [rbx + 0x1A0]
psrlq xmm6, 65
movdqu [rdi + 0x170], xmm6

movdqu xmm7, [rbx + 0x1A0]
psllq xmm7, 7
movdqu [rdi + 0x180], xmm7

movdqu xmm0, [rbx + 0x180]
movdqu xmm12, [rbx + 0x1B0]
psrlw xmm0, xmm12
movdqu [rdi + 0x190], xmm0

movdqu xmm1, [rbx + 0x180]
psraw xmm1, [rbx + 0x1C0]
movdqu [rdi + 0x1A0], xmm1

movdqu xmm2, [rbx + 0x180]
movdqu xmm13, [rbx + 0x1D0]
psllw xmm2, xmm13
movdqu [rdi + 0x1B0], xmm2

movdqu xmm3, [rbx + 0x190]
psrld xmm3, [rbx + 0x1E0]
movdqu [rdi + 0x1C0], xmm3

movdqu xmm4, [rbx + 0x190]
movdqu xmm14, [rbx + 0x1F0]
psrad xmm4, xmm14
movdqu [rdi + 0x1D0], xmm4

movdqu xmm5, [rbx + 0x190]
pslld xmm5, [rbx + 0x200]
movdqu [rdi + 0x1E0], xmm5

movdqu xmm6, [rbx + 0x1A0]
movdqu xmm15, [rbx + 0x210]
psrlq xmm6, xmm15
movdqu [rdi + 0x1F0], xmm6

movdqu xmm7, [rbx + 0x1A0]
psllq xmm7, [rbx + 0x220]
movdqu [rdi + 0x200], xmm7

movdqu xmm8, [rbx + 0x0E0]
paddq xmm8, [rbx + 0x0F0]
movdqu [rdi + 0x210], xmm8

movdqu xmm9, [rbx + 0x0F0]
psubq xmm9, [rbx + 0x0E0]
movdqu [rdi + 0x220], xmm9

pushfq
pop r14
xor r14, r15
mov [rdi + 0x060], r14
hlt
