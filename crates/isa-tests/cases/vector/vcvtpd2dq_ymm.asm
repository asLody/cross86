; Packed f64-to-i32 conversion must fit the ARM64EC scratch budget while
; preserving x86 flags. Cover truncation, current rounding, overflow, and NaN.

@stack

[init.reg]
rdi = 0x10010000

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010000 =
  66 66 66 66 66 66 fe 3f
  00 00 00 00 00 00 04 c0
  00 00 00 00 00 00 e0 41
  00 00 00 00 00 00 f8 7f

[expect.mem]
0x10010040 =
  01 00 00 00
  fe ff ff ff
  00 00 00 80
  00 00 00 80
0x10010050 =
  02 00 00 00
  fe ff ff ff
  00 00 00 80
  00 00 00 80
0x10010060 =
  00 00 00 00 00 00 00 00

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

vmovupd ymm1, [rdi]
vcvttpd2dq xmm0, ymm1
vmovdqu [rdi + 0x40], xmm0
vcvtpd2dq xmm2, ymm1
vmovdqu [rdi + 0x50], xmm2

pushfq
pop r14
xor r14, r15
mov [rdi + 0x60], r14
hlt
