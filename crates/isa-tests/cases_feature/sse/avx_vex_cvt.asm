; AVX VEX.128 conversion coverage.
; Covers:
;   vcvtps2pd/vcvtpd2ps/vcvtdq2ps/vcvtdq2pd
;   vcvtps2dq/vcvttps2dq
;   vcvtss2sd/vcvtsd2ss
;   vcvtsi2ss/vcvtsi2sd
;   vcvtss2si/vcvttsd2si

@stack

[profile]
has avx

[init.reg]
rbx = 0x10030000
rdi = 0x10031000
rax = 0xfffffffffffffff9
rcx = 0x0000000000000009
rsp = 0x10033000

[init.map]
0x10030000 = rw, 16384

[init.mem]
0x10030000 =
  00 00 c0 3f 00 00 10 c0
0x10030010 =
  00 00 00 00 00 00 0c 40 00 00 00 00 00 00 11 c0
0x10030020 =
  01 00 00 00 fe ff ff ff 03 00 00 00 fc ff ff ff
0x10030030 =
  05 00 00 00 fa ff ff ff
0x10030040 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
0x10030050 =
  33 33 f3 3f 9a 99 39 c0 66 66 46 40 33 33 83 c0
0x10030060 =
  ef be ad de ef be ad de 88 77 66 55 44 33 22 11
0x10030070 = u32:0x3fa00000
0x10030080 =
  aa bb cc dd 11 22 33 44 55 66 77 88 99 aa bb cc
0x10030090 = u64:0xc004000000000000
0x100300a0 =
  aa aa aa aa 11 22 33 44 55 66 77 88 99 aa bb cc
0x100300b0 =
  bb bb bb bb bb bb bb bb 10 20 30 40 50 60 70 80
0x100300c0 = u32:0x40500000
0x100300c8 = u64:0xc01f000000000000

[expect.mem]
0x10031000 =
  00 00 00 00 00 00 f8 3f 00 00 00 00 00 00 02 c0
0x10031010 =
  00 00 60 40 00 00 88 c0 00 00 00 00 00 00 00 00
0x10031020 =
  00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 c0
0x10031030 =
  00 00 00 00 00 00 14 40 00 00 00 00 00 00 18 c0
0x10031040 =
  01 00 00 00 fe ff ff ff 03 00 00 00 fc ff ff ff
0x10031050 =
  01 00 00 00 fe ff ff ff 03 00 00 00 fc ff ff ff
0x10031060 =
  00 00 00 00 00 00 f4 3f 88 77 66 55 44 33 22 11
0x10031070 =
  00 00 20 c0 11 22 33 44 55 66 77 88 99 aa bb cc
0x10031080 =
  00 00 e0 c0 11 22 33 44 55 66 77 88 99 aa bb cc
0x10031090 =
  00 00 00 00 00 00 22 40 10 20 30 40 50 60 70 80
0x100310a0 = u32:0x00000003
0x100310a8 = u64:0xfffffffffffffff9

--------
vcvtps2pd xmm1, [rbx + 0x000]
movupd [rdi + 0x00], xmm1

vcvtpd2ps xmm2, [rbx + 0x010]
movdqu [rdi + 0x10], xmm2

vcvtdq2ps xmm3, [rbx + 0x020]
movdqu [rdi + 0x20], xmm3

vcvtdq2pd xmm4, [rbx + 0x030]
movupd [rdi + 0x30], xmm4

vcvtps2dq xmm5, [rbx + 0x040]
movdqu [rdi + 0x40], xmm5

vcvttps2dq xmm6, [rbx + 0x050]
movdqu [rdi + 0x50], xmm6

movdqu xmm10, [rbx + 0x060]
vcvtss2sd xmm11, xmm10, [rbx + 0x070]
movupd [rdi + 0x60], xmm11

movdqu xmm12, [rbx + 0x080]
vcvtsd2ss xmm13, xmm12, [rbx + 0x090]
movdqu [rdi + 0x70], xmm13

movdqu xmm6, [rbx + 0x0a0]
vcvtsi2ss xmm7, xmm6, eax
movdqu [rdi + 0x80], xmm7

movupd xmm8, [rbx + 0x0b0]
vcvtsi2sd xmm9, xmm8, rcx
movupd [rdi + 0x90], xmm9

vcvtss2si eax, [rbx + 0x0c0]
mov [rdi + 0xa0], eax

vcvttsd2si rax, [rbx + 0x0c8]
mov [rdi + 0xa8], rax

hlt
