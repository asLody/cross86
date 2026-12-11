; Legacy SSE2/SSSE3 packed integer misc coverage.
; Covers:
;   paddb/paddw/paddd xmm, xmmm128
;   psubb/psubw/psubd xmm, xmmm128
;   pshufb xmm, xmmm128
;   pmulhrsw xmm, xmmm128
;   pabsb/pabsw/pabsd xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  10 0f 0e 0d 0c 0b 0a 09 08 07 06 05 04 03 02 01
0x10010010 =
  01 fe 7f 80 05 fa 07 f8 09 f6 0b f4 0d f2 0f f0
0x10010020 =
  ff ff 02 00 d0 8a 30 75 85 ff c8 01 eb fc 00 04
0x10010030 =
  e8 03 30 f8 30 75 d0 8a 7b 00 38 fe 15 03 00 fc
0x10010040 =
  ff ff ff ff 02 00 00 00 00 00 00 10 00 00 00 f0
0x10010050 =
  a0 86 01 00 c0 f2 fc ff 00 00 00 70 00 00 00 90
0x10010060 =
  01 01 01 01 02 02 02 02 03 03 03 03 04 04 04 04
0x10010070 =
  ff 02 fd 04 fb 06 f9 08 f7 0a f5 0c f3 0e f1 10
0x10010080 =
  01 00 fe ff 30 75 d0 8a d2 04 29 ee d2 1e 00 fc
0x10010090 =
  18 fc d0 07 d0 8a 30 75 2e fb d7 11 2e e1 00 04
0x100100a0 =
  01 00 00 00 fe ff ff ff 00 00 00 10 00 00 00 f0
0x100100b0 =
  60 79 fe ff 40 0d 03 00 00 00 00 90 00 00 00 70
0x100100c0 =
  00 01 80 0f 04 85 02 83 08 09 8a 0b 0c 8d 0e 07
0x100100d0 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
0x100100e0 =
  00 40 00 40 ff 7f 00 80 00 e0 00 e0 c7 cf c7 cf
0x100100f0 =
  00 40 00 c0 ff 7f 00 80 00 20 00 e0 39 30 c7 cf
0x10010100 =
  01 fe 7f 80 05 fa 07 f8 ff 02 fd 04 fb 06 f9 08
0x10010110 =
  e8 03 30 f8 ff 7f 00 80 7b 00 38 fe 15 03 00 fc
0x10010120 =
  a0 86 01 00 c0 f2 fc ff ff ff ff 7f 00 00 00 80

[expect.mem]
0x10011000 =
  11 0d 8d 8d 11 05 11 01 11 fd 11 f9 11 f5 11 f1
0x10011010 =
  e7 03 32 f8 00 00 00 00 00 00 00 00 00 00 00 00
0x10011020 =
  9f 86 01 00 c2 f2 fc ff 00 00 00 80 00 00 00 80
0x10011030 =
  fe 01 fc 03 f9 04 f7 06 f4 07 f2 09 ef 0a ed 0c
0x10011040 =
  17 fc d2 07 a0 15 60 ea 5c f6 ae 23 5c c2 00 08
0x10011050 =
  5f 79 fe ff 42 0d 03 00 00 00 00 80 00 00 00 80
0x10011060 =
  00 01 00 0f 04 00 02 00 08 09 00 0b 0c 00 0e 07
0x10011070 =
  00 20 00 e0 fe 7f 00 80 00 f8 00 08 d5 ed 2b 12
0x10011080 =
  01 02 7f 80 05 06 07 08 01 02 03 04 05 06 07 08
0x10011090 =
  e8 03 d0 07 ff 7f 00 80 7b 00 c8 01 15 03 00 04
0x100110a0 =
  a0 86 01 00 40 0d 03 00 ff ff ff 7f 00 00 00 80
0x100110b0 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x10]
paddb xmm0, [rbx + 0x00]
movdqu [rdi + 0x000], xmm0

movdqu xmm1, [rbx + 0x30]
movdqu xmm2, [rbx + 0x20]
paddw xmm1, xmm2
movdqu [rdi + 0x010], xmm1

movdqu xmm3, [rbx + 0x50]
paddd xmm3, [rbx + 0x40]
movdqu [rdi + 0x020], xmm3

movdqu xmm4, [rbx + 0x70]
movdqu xmm5, [rbx + 0x60]
psubb xmm4, xmm5
movdqu [rdi + 0x030], xmm4

movdqu xmm6, [rbx + 0x90]
psubw xmm6, [rbx + 0x80]
movdqu [rdi + 0x040], xmm6

movdqu xmm7, [rbx + 0xB0]
movdqu xmm8, [rbx + 0xA0]
psubd xmm7, xmm8
movdqu [rdi + 0x050], xmm7

movdqu xmm9, [rbx + 0xD0]
pshufb xmm9, [rbx + 0xC0]
movdqu [rdi + 0x060], xmm9

movdqu xmm10, [rbx + 0xF0]
pmulhrsw xmm10, [rbx + 0xE0]
movdqu [rdi + 0x070], xmm10

pabsb xmm12, [rbx + 0x100]
movdqu [rdi + 0x080], xmm12

movdqu xmm13, [rbx + 0x110]
pabsw xmm13, xmm13
movdqu [rdi + 0x090], xmm13

pabsd xmm15, [rbx + 0x120]
movdqu [rdi + 0x0A0], xmm15

pushfq
pop r14
xor r14, r15
mov [rdi + 0x0B0], r14
hlt
