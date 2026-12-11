; Legacy SSE4.1 PMOVSX/PMOVZX coverage.
; Covers:
;   pmovsxbw/pmovsxbd/pmovsxbq/pmovsxwd/pmovsxwq/pmovsxdq xmm, xmmm
;   pmovzxbw/pmovzxbd/pmovzxbq/pmovzxwd/pmovzxwq/pmovzxdq xmm, xmmm

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10012000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  80 7f fe 01 aa 55 00 ff 11 22 33 44 55 66 77 88
0x10010010 =
  80 7f fe 01 10 20 30 40 50 60 70 80 90 a0 b0 c0
0x10010020 =
  80 7f 12 34 56 78 9a bc de f0 11 22 33 44 55 66
0x10010030 =
  00 80 ff 7f fe ff 01 00 10 20 30 40 50 60 70 80
0x10010040 =
  00 80 ff 7f aa bb cc dd ee ff 00 11 22 33 44 55
0x10010050 =
  00 00 00 80 ff ff ff 7f 12 34 56 78 9a bc de f0
0x10010060 =
  ff 80 7f 01 02 10 20 40 11 22 33 44 55 66 77 88
0x10010070 =
  ff 80 7f 01 10 20 30 40 50 60 70 80 90 a0 b0 c0
0x10010080 =
  ff 80 12 34 56 78 9a bc de f0 11 22 33 44 55 66
0x10010090 =
  ff ff 00 80 ff 7f 01 00 10 20 30 40 50 60 70 80
0x100100a0 =
  ff ff 00 80 aa bb cc dd ee ff 00 11 22 33 44 55
0x100100b0 =
  ff ff ff ff 00 00 00 80 12 34 56 78 9a bc de f0

[expect.mem]
0x10012000 =
  80 ff 7f 00 fe ff 01 00 aa ff 55 00 00 00 ff ff
0x10012010 =
  80 ff ff ff 7f 00 00 00 fe ff ff ff 01 00 00 00
0x10012020 =
  80 ff ff ff ff ff ff ff 7f 00 00 00 00 00 00 00
0x10012030 =
  00 80 ff ff ff 7f 00 00 fe ff ff ff 01 00 00 00
0x10012040 =
  00 80 ff ff ff ff ff ff ff 7f 00 00 00 00 00 00
0x10012050 =
  00 00 00 80 ff ff ff ff ff ff ff 7f 00 00 00 00
0x10012060 =
  ff 00 80 00 7f 00 01 00 02 00 10 00 20 00 40 00
0x10012070 =
  ff 00 00 00 80 00 00 00 7f 00 00 00 01 00 00 00
0x10012080 =
  ff 00 00 00 00 00 00 00 80 00 00 00 00 00 00 00
0x10012090 =
  ff ff 00 00 00 80 00 00 ff 7f 00 00 01 00 00 00
0x100120a0 =
  ff ff 00 00 00 00 00 00 00 80 00 00 00 00 00 00
0x100120b0 =
  ff ff ff ff 00 00 00 00 00 00 00 80 00 00 00 00
0x100120c0 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

pmovsxbw xmm0, [rbx + 0x00]
movdqu [rdi + 0x000], xmm0

movdqu xmm1, [rbx + 0x10]
pmovsxbd xmm2, xmm1
movdqu [rdi + 0x010], xmm2

pmovsxbq xmm3, [rbx + 0x20]
movdqu [rdi + 0x020], xmm3

movdqu xmm4, [rbx + 0x30]
pmovsxwd xmm5, xmm4
movdqu [rdi + 0x030], xmm5

pmovsxwq xmm6, [rbx + 0x40]
movdqu [rdi + 0x040], xmm6

movdqu xmm7, [rbx + 0x50]
pmovsxdq xmm8, xmm7
movdqu [rdi + 0x050], xmm8

pmovzxbw xmm9, [rbx + 0x60]
movdqu [rdi + 0x060], xmm9

movdqu xmm10, [rbx + 0x70]
pmovzxbd xmm11, xmm10
movdqu [rdi + 0x070], xmm11

pmovzxbq xmm12, [rbx + 0x80]
movdqu [rdi + 0x080], xmm12

movdqu xmm13, [rbx + 0x90]
pmovzxwd xmm14, xmm13
movdqu [rdi + 0x090], xmm14

pmovzxwq xmm15, [rbx + 0xA0]
movdqu [rdi + 0x0A0], xmm15

movdqu xmm1, [rbx + 0xB0]
pmovzxdq xmm2, xmm1
movdqu [rdi + 0x0B0], xmm2

pushfq
pop r14
xor r14, r15
mov [rdi + 0x0C0], r14
hlt
