; Legacy SSE move / logical coverage.
; Covers:
;   movups/movupd xmm, xmmm128
;   movups/movupd xmmm128, xmm
;   movaps/movapd xmm, xmmm128
;   movaps/movapd xmmm128, xmm
;   movss/movsd xmm, xmmm32/xmmm64
;   movss/movsd xmmm32/xmmm64, xmm
;   andps/andpd/andnps/andnpd/orps/orpd/xorps/xorpd
;   pand/pandn/por/pxor
;   movmskps/movmskpd r32/r64
;   movdqa/movdqu xmm, xmmm128
;   movdqa/movdqu xmmm128, xmm
;   lddqu xmm, m128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 01 02 03 10 11 12 13 20 21 22 23 30 31 32 33
0x10010010 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10010020 =
  ff 00 ff 00 ff 00 ff 00 ff 00 ff 00 ff 00 ff 00
0x10010030 =
  0f 0f 0f 0f f0 f0 f0 f0 aa aa aa aa 55 55 55 55
0x10010040 =
  00 00 00 80 ff ff ff 7f ff ff ff ff 01 00 00 00
0x10010050 =
  00 00 00 00 00 00 00 80 00 00 00 00 00 00 00 7f

[expect.mem]
0x10011000 =
  01 02 03 10 11 12 13 20 21 22 23 30 31 32 33 40
0x10011010 =
  01 02 03 10 11 12 13 20 21 22 23 30 31 32 33 40
0x10011020 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10011030 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10011040 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10011050 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10011060 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10011070 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10011080 =
  00 01 02 03 00 00 00 00 00 00 00 00 00 00 00 00
0x10011090 =
  00 01 02 03 10 11 12 13 00 00 00 00 00 00 00 00
0x100110a0 =
  00 01 02 03 50 51 52 53 60 61 62 63 70 71 72 73
0x100110b0 =
  00 01 02 03 10 11 12 13 60 61 62 63 70 71 72 73
0x100110c0 = 00 01 02 03
0x100110c8 = 00 01 02 03 10 11 12 13
0x100110d0 =
  0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55 00
0x100110e0 =
  0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55 00
0x100110f0 =
  00 0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55
0x10011100 =
  00 0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55
0x10011110 =
  ff 0f ff 0f ff f0 ff f0 ff aa ff aa ff 55 ff 55
0x10011120 =
  ff 0f ff 0f ff f0 ff f0 ff aa ff aa ff 55 ff 55
0x10011130 =
  f0 0f f0 0f 0f f0 0f f0 55 aa 55 aa aa 55 aa 55
0x10011140 =
  f0 0f f0 0f 0f f0 0f f0 55 aa 55 aa aa 55 aa 55
0x10011150 = u32:0x00000005
0x10011158 = u64:0x0000000000000005
0x10011160 = u32:0x00000001
0x10011168 = u64:0x0000000000000001
0x10011170 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x10011180 =
  01 02 03 10 11 12 13 20 21 22 23 30 31 32 33 40
0x10011190 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x100111a0 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x100111b0 =
  01 02 03 10 11 12 13 20 21 22 23 30 31 32 33 40
0x100111c0 =
  40 41 42 43 50 51 52 53 60 61 62 63 70 71 72 73
0x100111d0 = u64:0x0000000000000000
0x100111f0 =
  ef cd ab 89 00 00 00 00 00 00 00 00 00 00 00 00
0x10011200 =
  10 11 12 13 00 00 00 00 00 00 00 00 00 00 00 00
0x10011210 = 40 41 42 43
0x10011214 = 00 01 02 03
0x10011220 =
  88 77 66 55 44 33 22 11 00 00 00 00 00 00 00 00
0x10011230 =
  40 41 42 43 50 51 52 53 00 00 00 00 00 00 00 00
0x10011240 = u64:0x5352515043424140
0x10011248 = u64:0x2013121110030201
0x10011250 =
  00 01 02 03 10 11 12 13 00 00 00 00 00 00 00 00
0x10011260 =
  20 21 22 23 30 31 32 33 00 00 00 00 00 00 00 00
0x10011270 =
  00 01 02 03 10 11 ef be 20 21 22 23 30 31 32 33
0x10011280 =
  00 01 02 03 10 11 12 13 20 21 22 23 30 31 88 77
0x10011290 =
  00 01 02 03 10 11 12 13 20 21 22 23 42 43 32 33
0x100112a0 = u32:0x00005352
0x100112a8 = u64:0x0000000000007170
0x100112b0 = 42 43
0x100112c0 =
  0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55 00
0x100112d0 =
  00 0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55
0x100112e0 =
  ff 0f ff 0f ff f0 ff f0 ff aa ff aa ff 55 ff 55
0x100112f0 =
  f0 0f f0 0f 0f f0 0f f0 55 aa 55 aa aa 55 aa 55

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movups xmm0, [rbx + 1]
movdqu [rdi + 0x000], xmm0

movupd xmm1, [rbx + 1]
movdqu [rdi + 0x010], xmm1

movaps xmm2, [rbx + 0x10]
movups [rdi + 0x020], xmm2
movupd [rdi + 0x030], xmm2

movaps xmm3, [rbx + 0x10]
movdqu [rdi + 0x040], xmm3

movapd xmm4, [rbx + 0x10]
movdqu [rdi + 0x050], xmm4

movaps [rdi + 0x060], xmm3
movapd [rdi + 0x070], xmm4

movss xmm5, [rbx + 0x00]
movdqu [rdi + 0x080], xmm5

movsd xmm6, [rbx + 0x00]
movdqu [rdi + 0x090], xmm6

movaps xmm7, [rbx + 0x10]
movaps xmm8, [rbx + 0x00]
movss xmm7, xmm8
movdqu [rdi + 0x0a0], xmm7

movaps xmm7, [rbx + 0x10]
movsd xmm7, xmm8
movdqu [rdi + 0x0b0], xmm7

movss [rdi + 0x0c0], xmm8
movsd [rdi + 0x0c8], xmm8

movaps xmm9, [rbx + 0x20]
andps xmm9, [rbx + 0x30]
movdqu [rdi + 0x0d0], xmm9

movaps xmm9, [rbx + 0x20]
andpd xmm9, [rbx + 0x30]
movdqu [rdi + 0x0e0], xmm9

movaps xmm9, [rbx + 0x20]
andnps xmm9, [rbx + 0x30]
movdqu [rdi + 0x0f0], xmm9

movaps xmm9, [rbx + 0x20]
andnpd xmm9, [rbx + 0x30]
movdqu [rdi + 0x100], xmm9

movaps xmm9, [rbx + 0x20]
orps xmm9, [rbx + 0x30]
movdqu [rdi + 0x110], xmm9

movaps xmm9, [rbx + 0x20]
orpd xmm9, [rbx + 0x30]
movdqu [rdi + 0x120], xmm9

movaps xmm9, [rbx + 0x20]
xorps xmm9, [rbx + 0x30]
movdqu [rdi + 0x130], xmm9

movaps xmm9, [rbx + 0x20]
xorpd xmm9, [rbx + 0x30]
movdqu [rdi + 0x140], xmm9

movaps xmm9, [rbx + 0x20]
pand xmm9, [rbx + 0x30]
movdqu [rdi + 0x2c0], xmm9

movaps xmm9, [rbx + 0x20]
pandn xmm9, [rbx + 0x30]
movdqu [rdi + 0x2d0], xmm9

movaps xmm9, [rbx + 0x20]
por xmm9, [rbx + 0x30]
movdqu [rdi + 0x2e0], xmm9

movaps xmm9, [rbx + 0x20]
pxor xmm9, [rbx + 0x30]
movdqu [rdi + 0x2f0], xmm9

movaps xmm10, [rbx + 0x40]
movmskps eax, xmm10
mov [rdi + 0x150], eax
movmskps rax, xmm10
mov [rdi + 0x158], rax

movaps xmm11, [rbx + 0x50]
movmskpd eax, xmm11
mov [rdi + 0x160], eax
movmskpd rax, xmm11
mov [rdi + 0x168], rax

movdqa xmm12, [rbx + 0x10]
movdqu [rdi + 0x170], xmm12

movdqu xmm13, [rbx + 1]
movdqu [rdi + 0x180], xmm13

movdqa [rdi + 0x190], xmm12
movdqu [rdi + 0x1a0], xmm12

lddqu xmm14, [rbx + 1]
movdqu [rdi + 0x1b0], xmm14

movaps xmm3, xmm3
movdqu [rdi + 0x1c0], xmm3

xorps xmm15, xmm15
movdqu [rdi + 0x1d0], xmm15

mov edx, 0x89abcdef
movd xmm0, edx
movdqu [rdi + 0x1f0], xmm0

movd xmm1, [rbx + 0x04]
movdqu [rdi + 0x200], xmm1

movd eax, xmm12
mov [rdi + 0x210], eax
movd [rdi + 0x214], xmm8

mov rdx, 0x1122334455667788
movq xmm3, rdx
movdqu [rdi + 0x220], xmm3

movq xmm4, xmm12
movdqu [rdi + 0x230], xmm4

movq rax, xmm12
mov [rdi + 0x240], rax
movq [rdi + 0x248], xmm14

movaps xmm5, [rbx + 0x00]
movq xmm5, xmm5
movdqu [rdi + 0x250], xmm5

movq xmm6, [rbx + 0x08]
movdqu [rdi + 0x260], xmm6

movaps xmm7, [rbx + 0x00]
mov ecx, 0xfacebeef
pinsrw xmm7, ecx, 0x0b
movdqu [rdi + 0x270], xmm7

movaps xmm7, [rbx + 0x00]
mov r8, 0x1122334455667788
pinsrw xmm7, r8, 0x0f
movdqu [rdi + 0x280], xmm7

movaps xmm7, [rbx + 0x00]
pinsrw xmm7, [rbx + 0x12], 0x0e
movdqu [rdi + 0x290], xmm7

movaps xmm8, [rbx + 0x10]
pextrw eax, xmm8, 0x0b
mov [rdi + 0x2a0], eax

pextrw rax, xmm8, 0x0e
mov [rdi + 0x2a8], rax

pextrw [rdi + 0x2b0], xmm8, 0x09

pushfq
pop r14
xor r14, r15
mov [rdi + 0x1e0], r14
hlt
