; Legacy SSE shuffle / lane-move coverage.
; Covers:
;   movhlps/movlhps
;   movlps/movlpd/movhps/movhpd xmm, m64
;   movlps/movlpd/movhps/movhpd m64, xmm
;   movsldup/movshdup/movddup
;   unpcklps/unpcklpd/unpckhps/unpckhpd
;   shufps/shufpd
;   pshufd/pshufhw/pshuflw
;   psrldq/pslldq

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

[expect.mem]
0x10011000 =
  60 61 62 63 70 71 72 73 20 21 22 23 30 31 32 33
0x10011010 =
  00 01 02 03 10 11 12 13 40 41 42 43 50 51 52 53
0x10011020 =
  00 01 02 03 10 11 12 13 60 61 62 63 70 71 72 73
0x10011030 =
  00 01 02 03 10 11 12 13 60 61 62 63 70 71 72 73
0x10011040 =
  40 41 42 43 50 51 52 53 00 01 02 03 10 11 12 13
0x10011050 =
  40 41 42 43 50 51 52 53 00 01 02 03 10 11 12 13
0x10011060 = 40 41 42 43 50 51 52 53
0x10011068 = 40 41 42 43 50 51 52 53
0x10011070 = 60 61 62 63 70 71 72 73
0x10011078 = 60 61 62 63 70 71 72 73
0x10011080 =
  00 01 02 03 00 01 02 03 20 21 22 23 20 21 22 23
0x10011090 =
  10 11 12 13 10 11 12 13 30 31 32 33 30 31 32 33
0x100110a0 =
  00 01 02 03 10 11 12 13 00 01 02 03 10 11 12 13
0x100110b0 =
  00 01 02 03 40 41 42 43 10 11 12 13 50 51 52 53
0x100110c0 =
  00 01 02 03 10 11 12 13 40 41 42 43 50 51 52 53
0x100110d0 =
  20 21 22 23 60 61 62 63 30 31 32 33 70 71 72 73
0x100110e0 =
  20 21 22 23 30 31 32 33 60 61 62 63 70 71 72 73
0x100110f0 =
  30 31 32 33 20 21 22 23 50 51 52 53 40 41 42 43
0x10011100 =
  20 21 22 23 30 31 32 33 40 41 42 43 50 51 52 53
0x10011110 =
  20 21 22 23 30 31 32 33 00 01 02 03 10 11 12 13
0x10011120 =
  12 13 10 11 02 03 00 01 20 21 22 23 30 31 32 33
0x10011130 =
  00 01 02 03 10 11 12 13 30 31 32 33 20 21 22 23
0x10011140 =
  11 12 13 20 21 22 23 30 31 32 33 00 00 00 00 00
0x10011150 =
  00 00 00 00 00 00 00 00 01 02 03 10 11 12 13 20
0x10011160 = u64:0x0000000000000000
0x10011170 =
  00 01 02 03 10 11 12 13 40 41 42 43 50 51 52 53
0x10011180 =
  20 21 22 23 30 31 32 33 60 61 62 63 70 71 72 73
0x10011190 =
  00 40 01 41 02 42 03 43 10 50 11 51 12 52 13 53
0x100111a0 =
  00 01 40 41 02 03 42 43 10 11 50 51 12 13 52 53
0x100111b0 =
  00 01 02 03 40 41 42 43 10 11 12 13 50 51 52 53
0x100111c0 =
  20 60 21 61 22 62 23 63 30 70 31 71 32 72 33 73
0x100111d0 =
  20 21 60 61 22 23 62 63 30 31 70 71 32 33 72 73
0x100111e0 =
  20 21 22 23 60 61 62 63 30 31 32 33 70 71 72 73

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movaps xmm0, [rbx + 0x00]
movaps xmm1, [rbx + 0x10]
movhlps xmm0, xmm1
movdqu [rdi + 0x000], xmm0

movaps xmm0, [rbx + 0x00]
movaps xmm1, [rbx + 0x10]
movlhps xmm0, xmm1
movdqu [rdi + 0x010], xmm0

movaps xmm0, [rbx + 0x10]
movlps xmm0, [rbx + 0x00]
movdqu [rdi + 0x020], xmm0

movaps xmm0, [rbx + 0x10]
movlpd xmm0, [rbx + 0x00]
movdqu [rdi + 0x030], xmm0

movaps xmm0, [rbx + 0x10]
movhps xmm0, [rbx + 0x00]
movdqu [rdi + 0x040], xmm0

movaps xmm0, [rbx + 0x10]
movhpd xmm0, [rbx + 0x00]
movdqu [rdi + 0x050], xmm0

movaps xmm1, [rbx + 0x10]
movlps [rdi + 0x060], xmm1
movlpd [rdi + 0x068], xmm1
movhps [rdi + 0x070], xmm1
movhpd [rdi + 0x078], xmm1

movsldup xmm2, [rbx + 0x00]
movdqu [rdi + 0x080], xmm2

movshdup xmm3, [rbx + 0x00]
movdqu [rdi + 0x090], xmm3

movddup xmm4, [rbx + 0x00]
movdqu [rdi + 0x0a0], xmm4

movaps xmm5, [rbx + 0x00]
unpcklps xmm5, [rbx + 0x10]
movdqu [rdi + 0x0b0], xmm5

movaps xmm5, [rbx + 0x00]
unpcklpd xmm5, [rbx + 0x10]
movdqu [rdi + 0x0c0], xmm5

movaps xmm5, [rbx + 0x00]
unpckhps xmm5, [rbx + 0x10]
movdqu [rdi + 0x0d0], xmm5

movaps xmm5, [rbx + 0x00]
unpckhpd xmm5, [rbx + 0x10]
movdqu [rdi + 0x0e0], xmm5

movaps xmm6, [rbx + 0x00]
shufps xmm6, [rbx + 0x10], 0x1b
movdqu [rdi + 0x0f0], xmm6

movaps xmm6, [rbx + 0x00]
shufpd xmm6, [rbx + 0x10], 0x01
movdqu [rdi + 0x100], xmm6

pshufd xmm7, [rbx + 0x00], 0x4e
movdqu [rdi + 0x110], xmm7

pshuflw xmm8, [rbx + 0x00], 0x1b
movdqu [rdi + 0x120], xmm8

pshufhw xmm9, [rbx + 0x00], 0x4e
movdqu [rdi + 0x130], xmm9

movaps xmm10, [rbx + 0x00]
psrldq xmm10, 5
movdqu [rdi + 0x140], xmm10

movaps xmm10, [rbx + 0x00]
pslldq xmm10, 7
movdqu [rdi + 0x150], xmm10

movaps xmm11, [rbx + 0x00]
punpcklqdq xmm11, [rbx + 0x10]
movdqu [rdi + 0x170], xmm11

movaps xmm11, [rbx + 0x00]
punpckhqdq xmm11, [rbx + 0x10]
movdqu [rdi + 0x180], xmm11

movaps xmm12, [rbx + 0x00]
punpcklbw xmm12, [rbx + 0x10]
movdqu [rdi + 0x190], xmm12

movaps xmm12, [rbx + 0x00]
punpcklwd xmm12, [rbx + 0x10]
movdqu [rdi + 0x1a0], xmm12

movaps xmm12, [rbx + 0x00]
punpckldq xmm12, [rbx + 0x10]
movdqu [rdi + 0x1b0], xmm12

movaps xmm12, [rbx + 0x00]
punpckhbw xmm12, [rbx + 0x10]
movdqu [rdi + 0x1c0], xmm12

movaps xmm12, [rbx + 0x00]
punpckhwd xmm12, [rbx + 0x10]
movdqu [rdi + 0x1d0], xmm12

movaps xmm12, [rbx + 0x00]
punpckhdq xmm12, [rbx + 0x10]
movdqu [rdi + 0x1e0], xmm12

pushfq
pop r14
xor r14, r15
mov [rdi + 0x160], r14
hlt
