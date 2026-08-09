; Legacy SSE/SSE2 floating-point arithmetic and scalar convert coverage.
; Covers:
;   sqrtps xmm, xmmm128
;   sqrtpd xmm, xmmm128
;   sqrtss xmm, xmmm32
;   sqrtsd xmm, xmmm64
;   addps xmm, xmmm128
;   addpd xmm, xmmm128
;   addss xmm, xmmm32
;   addsd xmm, xmmm64
;   mulps xmm, xmmm128
;   mulpd xmm, xmmm128
;   mulss xmm, xmmm32
;   mulsd xmm, xmmm64
;   cvtss2sd xmm, xmmm32
;   cvtsd2ss xmm, xmmm64
;   subps xmm, xmmm128
;   subpd xmm, xmmm128
;   subss xmm, xmmm32
;   subsd xmm, xmmm64
;   divps xmm, xmmm128
;   divpd xmm, xmmm128
;   divss xmm, xmmm32
;   divsd xmm, xmmm64

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 c0 3f 00 00 00 c0 00 00 40 40 00 00 90 c0
0x10010010 =
  00 00 00 40 00 00 00 3f 00 00 80 bf 00 00 00 c0
0x10010020 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 10 c0
0x10010030 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 e0 3f
0x10010040 =
  00 00 80 40 00 00 10 41 00 00 80 41 00 00 c8 41
0x10010050 =
  00 00 00 00 00 00 10 40 00 00 00 00 00 00 22 40
0x10010060 =
  00 00 14 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10010070 = u32:0x40000000
0x10010074 = u32:0x40800000
0x10010078 = u32:0x3fc00000
0x10010080 =
  00 00 00 00 00 80 22 40 00 00 00 00 00 00 1e c0
0x10010090 = u64:0x4000000000000000
0x10010098 = u64:0x4010000000000000
0x100100a0 = u64:0x3ff8000000000000

[expect.mem]
0x10011000 =
  00 00 60 40 00 00 c0 bf 00 00 00 40 00 00 d0 c0
0x10011010 =
  00 00 00 00 00 00 0c 40 00 00 00 00 00 00 0c c0
0x10011020 =
  00 00 00 bf 00 00 20 c0 00 00 80 40 00 00 20 c0
0x10011030 =
  00 00 00 00 00 00 e0 bf 00 00 00 00 00 00 12 c0
0x10011040 =
  00 00 40 40 00 00 80 bf 00 00 40 c0 00 00 10 41
0x10011050 =
  00 00 00 00 00 00 08 40 00 00 00 00 00 00 00 c0
0x10011060 =
  00 00 40 3f 00 00 80 c0 00 00 40 c0 00 00 10 40
0x10011070 =
  00 00 00 00 00 00 e8 3f 00 00 00 00 00 00 20 c0
0x10011080 =
  00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40
0x10011090 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 08 40
0x100110a0 =
  00 00 34 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110b0 =
  00 00 e8 40 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110c0 =
  00 00 94 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110d0 =
  00 00 94 40 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110e0 =
  00 00 00 40 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x100110f0 =
  00 00 00 00 00 80 26 40 00 00 00 00 00 00 1e c0
0x10011100 =
  00 00 00 00 00 00 1d 40 00 00 00 00 00 00 1e c0
0x10011110 =
  00 00 00 00 00 80 32 40 00 00 00 00 00 00 1e c0
0x10011120 =
  00 00 00 00 00 80 12 40 00 00 00 00 00 00 1e c0
0x10011130 =
  00 00 00 00 00 00 00 40 00 00 00 00 00 00 1e c0
0x10011140 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 1e c0
0x10011150 =
  00 00 c0 3f 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10011160 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x000]
movdqu xmm1, [rbx + 0x010]
addps xmm0, xmm1
movdqu [rdi + 0x000], xmm0

movupd xmm2, [rbx + 0x020]
addpd xmm2, [rbx + 0x030]
movupd [rdi + 0x010], xmm2

movdqu xmm3, [rbx + 0x000]
subps xmm3, [rbx + 0x010]
movdqu [rdi + 0x020], xmm3

movupd xmm4, [rbx + 0x020]
movupd xmm5, [rbx + 0x030]
subpd xmm4, xmm5
movupd [rdi + 0x030], xmm4

movdqu xmm6, [rbx + 0x000]
movdqu xmm7, [rbx + 0x010]
mulps xmm6, xmm7
movdqu [rdi + 0x040], xmm6

movupd xmm8, [rbx + 0x020]
mulpd xmm8, [rbx + 0x030]
movupd [rdi + 0x050], xmm8

movdqu xmm9, [rbx + 0x000]
divps xmm9, [rbx + 0x010]
movdqu [rdi + 0x060], xmm9

movupd xmm10, [rbx + 0x020]
movupd xmm11, [rbx + 0x030]
divpd xmm10, xmm11
movupd [rdi + 0x070], xmm10

sqrtps xmm12, [rbx + 0x040]
movdqu [rdi + 0x080], xmm12

sqrtpd xmm13, [rbx + 0x050]
movupd [rdi + 0x090], xmm13

movdqu xmm14, [rbx + 0x060]
addss xmm14, [rbx + 0x070]
movdqu [rdi + 0x0a0], xmm14

movdqu xmm14, [rbx + 0x060]
subss xmm14, [rbx + 0x070]
movdqu [rdi + 0x0b0], xmm14

movdqu xmm14, [rbx + 0x060]
mulss xmm14, [rbx + 0x070]
movdqu [rdi + 0x0c0], xmm14

movdqu xmm14, [rbx + 0x060]
divss xmm14, [rbx + 0x070]
movdqu [rdi + 0x0d0], xmm14

movdqu xmm14, [rbx + 0x060]
sqrtss xmm14, [rbx + 0x074]
movdqu [rdi + 0x0e0], xmm14

movupd xmm15, [rbx + 0x080]
addsd xmm15, [rbx + 0x090]
movupd [rdi + 0x0f0], xmm15

movupd xmm15, [rbx + 0x080]
subsd xmm15, [rbx + 0x090]
movupd [rdi + 0x100], xmm15

movupd xmm15, [rbx + 0x080]
mulsd xmm15, [rbx + 0x090]
movupd [rdi + 0x110], xmm15

movupd xmm15, [rbx + 0x080]
divsd xmm15, [rbx + 0x090]
movupd [rdi + 0x120], xmm15

movupd xmm15, [rbx + 0x080]
sqrtsd xmm15, [rbx + 0x098]
movupd [rdi + 0x130], xmm15

movss xmm0, [rbx + 0x078]
movupd xmm15, [rbx + 0x080]
cvtss2sd xmm15, xmm0
movupd [rdi + 0x140], xmm15

movdqu xmm14, [rbx + 0x060]
cvtsd2ss xmm14, [rbx + 0x0a0]
movdqu [rdi + 0x150], xmm14

pushfq
pop r14
xor r14, r15
mov [rdi + 0x160], r14
hlt
