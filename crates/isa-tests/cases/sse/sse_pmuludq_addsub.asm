; Legacy SSE2/SSE3 mixed coverage for PMULUDQ and ADDSUB.
; Covers:
;   pmuludq xmm, xmmm128
;   addsubps xmm, xmmm128
;   addsubpd xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  ff ff ff ff 02 00 00 00 78 56 34 12 f0 de bc 9a
0x10010010 =
  03 00 00 00 04 00 00 00 10 00 00 00 20 00 00 00
0x10010020 =
  00 00 28 41 00 00 10 c0 00 00 c8 42 00 00 4a c2
0x10010030 =
  00 00 a0 3f 00 00 80 40 00 00 00 bf 00 00 28 41
0x10010040 =
  00 00 00 00 00 00 0c 40 00 00 00 00 00 80 20 c0
0x10010050 =
  00 00 00 00 00 00 f4 3f 00 00 00 00 00 00 04 40

[expect.mem]
0x10011000 =
  fd ff ff ff 02 00 00 00 80 67 45 23 01 00 00 00
0x10011010 =
  00 00 14 41 00 00 e0 3f 00 00 c9 42 00 00 20 c2
0x10011020 =
  00 00 00 00 00 00 02 40 00 00 00 00 00 00 17 c0
0x10011030 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x00]
pmuludq xmm0, [rbx + 0x10]
movdqu [rdi + 0x000], xmm0

movaps xmm1, [rbx + 0x20]
addsubps xmm1, [rbx + 0x30]
movaps [rdi + 0x010], xmm1

movapd xmm2, [rbx + 0x40]
movapd xmm3, [rbx + 0x50]
addsubpd xmm2, xmm3
movapd [rdi + 0x020], xmm2

pushfq
pop r14
xor r14, r15
mov [rdi + 0x030], r14
hlt
