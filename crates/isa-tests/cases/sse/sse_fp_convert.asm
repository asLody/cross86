; Legacy SSE2 float/int vector conversion coverage.
; Covers:
;   cvtps2pd xmm, xmmm64
;   cvtdq2pd xmm, xmmm64
;   cvtpd2ps xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 c0 3f 00 00 10 c0
0x10010010 =
  2a 00 00 00 f7 ff ff ff
0x10010020 =
  00 00 00 00 00 00 0c 40 00 00 00 00 00 00 19 c0

[expect.mem]
0x10011000 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 02 c0
0x10011010 =
  00 00 00 00 00 00 45 40 00 00 00 00 00 00 22 c0
0x10011020 =
  00 00 60 40 00 00 c8 c0 00 00 00 00 00 00 00 00
0x10011030 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

cvtps2pd xmm0, [rbx + 0x00]
movdqu [rdi + 0x000], xmm0

movq xmm1, [rbx + 0x10]
cvtdq2pd xmm1, xmm1
movdqu [rdi + 0x010], xmm1

cvtpd2ps xmm2, [rbx + 0x20]
movdqu [rdi + 0x020], xmm2

pushfq
pop r14
xor r14, r15
mov [rdi + 0x030], r14
hlt
