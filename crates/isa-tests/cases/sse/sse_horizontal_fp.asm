; Legacy SSE3 horizontal packed FP coverage.
; Covers:
;   haddps xmm, xmmm128
;   haddpd xmm, xmmm128
;   hsubps xmm, xmmm128
;   hsubpd xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 80 3e 00 00 40 3f 00 00 a0 c0 00 00 00 41
0x10010010 =
  00 00 c0 3f 00 00 00 c0 00 00 20 41 00 00 a0 c1
0x10010020 =
  00 00 00 00 00 00 00 c0 00 00 00 00 00 00 16 c0
0x10010030 =
  00 00 00 00 00 00 20 40 00 00 00 00 00 00 f4 3f
0x10010040 =
  00 00 00 00 00 00 02 40 00 00 00 00 00 00 10 40
0x10010050 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 0c c0
0x10010060 =
  00 00 80 40 00 00 80 bf 00 00 10 41 00 00 60 40
0x10010070 =
  00 00 c0 40 00 00 c0 3f 00 00 00 c0 00 00 08 c1

[expect.mem]
0x10011000 =
  00 00 00 bf 00 00 20 c1 00 00 80 3f 00 00 40 40
0x10011010 =
  00 00 00 00 00 00 04 c0 00 00 00 00 00 00 19 40
0x10011020 =
  00 00 90 40 00 00 d0 40 00 00 a0 40 00 00 b0 40
0x10011030 =
  00 00 00 00 00 00 1b 40 00 00 00 00 00 00 0c 40
0x10011040 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movaps xmm0, [rbx + 0x10]
haddps xmm0, [rbx + 0x00]
movaps [rdi + 0x000], xmm0

movapd xmm1, [rbx + 0x50]
haddpd xmm1, [rbx + 0x40]
movapd [rdi + 0x010], xmm1

movaps xmm2, [rbx + 0x70]
hsubps xmm2, [rbx + 0x60]
movaps [rdi + 0x020], xmm2

movapd xmm3, [rbx + 0x30]
hsubpd xmm3, [rbx + 0x20]
movapd [rdi + 0x030], xmm3

pushfq
pop r14
xor r14, r15
mov [rdi + 0x040], r14
hlt
