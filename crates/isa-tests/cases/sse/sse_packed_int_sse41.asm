; Legacy SSE4.1 packed integer blend/minmax/multiply coverage.
; Covers:
;   pblendvb/blendvps/blendvpd xmm, xmmm128
;   pblendw xmm, xmmm128, imm8
;   pcmpgtq xmm, xmmm128
;   pminsb/pminsd/pminuw/pminud xmm, xmmm128
;   pmaxsb/pmaxsd/pmaxuw/pmaxud xmm, xmmm128
;   pmuldq/pmulld xmm, xmmm128

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10012000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  80 00 ff 7f 00 80 00 00 01 82 03 84 00 00 00 80
0x10010010 =
  10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f
0x10010020 =
  a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af
0x10010030 =
  11 11 11 11 22 22 22 22 33 33 33 33 44 44 44 44
0x10010040 =
  aa aa aa aa bb bb bb bb cc cc cc cc dd dd dd dd
0x10010050 =
  11 11 11 11 11 11 11 11 22 22 22 22 22 22 22 22
0x10010060 =
  aa aa aa aa aa aa aa aa bb bb bb bb bb bb bb bb
0x10010070 =
  11 00 22 00 33 00 44 00 55 00 66 00 77 00 88 00
0x10010080 =
  11 11 22 22 33 33 44 44 55 55 66 66 77 77 88 88
0x10010090 =
  fb ff ff ff ff ff ff ff 06 00 00 00 00 00 00 00
0x100100a0 =
  f6 ff ff ff ff ff ff ff 07 00 00 00 00 00 00 00
0x100100b0 =
  7f 80 ff 05 28 d8 0a f6 64 9c 1e e2 00 01 fe 02
0x100100c0 =
  7e 88 fe 07 23 d3 0f ec 65 a6 19 d8 01 00 ff 03
0x100100d0 =
  00 94 35 77 00 6c ca 88 15 cd 5b 07 eb 32 a4 f8
0x100100e0 =
  00 2f 68 59 00 8b d4 82 16 cd 5b 07 00 3e 14 f4
0x100100f0 =
  00 00 ff ff 01 00 f4 01 00 80 e8 03 2a 00 60 ea
0x10010100 =
  01 00 39 30 00 00 bc 02 30 75 d0 07 2b 00 5f ea
0x10010110 =
  00 00 00 00 ff ff ff ff a0 86 01 00 00 28 6b ee
0x10010120 =
  01 00 00 00 ff ff ff 7f 9f 86 01 00 01 28 6b ee
0x10010130 =
  7f 80 ff 05 28 d8 0a f6 64 9c 1e e2 00 01 fe 02
0x10010140 =
  7e 88 fe 07 23 d3 0f ec 65 a6 19 d8 01 00 ff 03
0x10010150 =
  00 94 35 77 00 6c ca 88 15 cd 5b 07 eb 32 a4 f8
0x10010160 =
  00 2f 68 59 00 8b d4 82 16 cd 5b 07 00 3e 14 f4
0x10010170 =
  00 00 ff ff 01 00 f4 01 00 80 e8 03 2a 00 60 ea
0x10010180 =
  01 00 39 30 00 00 bc 02 30 75 d0 07 2b 00 5f ea
0x10010190 =
  00 00 00 00 ff ff ff ff a0 86 01 00 00 28 6b ee
0x100101a0 =
  01 00 00 00 ff ff ff 7f 9f 86 01 00 01 28 6b ee
0x100101b0 =
  03 00 00 00 fc ff ff ff c0 f2 fc ff 11 00 00 00
0x100101c0 =
  05 00 00 00 06 00 00 00 30 75 00 00 fe ff ff ff
0x100101d0 =
  00 00 00 70 fd ff ff ff 15 cd 5b 07 00 6c ca 88
0x100101e0 =
  04 00 00 00 07 00 00 00 fb ff ff ff fe ff ff ff

[expect.mem]
0x10012000 =
  a0 11 a2 13 14 a5 16 17 18 a9 1a ab 1c 1d 1e af
0x10012010 =
  11 11 11 11 22 22 22 22 cc cc cc cc dd dd dd dd
0x10012020 =
  11 11 11 11 11 11 11 11 bb bb bb bb bb bb bb bb
0x10012030 =
  11 00 22 22 33 00 44 00 55 55 66 66 77 00 88 88
0x10012040 =
  ff ff ff ff ff ff ff ff 00 00 00 00 00 00 00 00
0x10012050 =
  7e 80 fe 05 23 d3 0a ec 64 9c 19 d8 00 00 fe 02
0x10012060 =
  00 2f 68 59 00 8b d4 82 15 cd 5b 07 00 3e 14 f4
0x10012070 =
  00 00 39 30 00 00 f4 01 30 75 e8 03 2a 00 5f ea
0x10012080 =
  00 00 00 00 ff ff ff 7f 9f 86 01 00 00 28 6b ee
0x10012090 =
  7f 88 ff 07 28 d8 0f f6 65 a6 1e e2 01 01 ff 03
0x100120a0 =
  00 94 35 77 00 6c ca 88 16 cd 5b 07 eb 32 a4 f8
0x100120b0 =
  01 00 ff ff 01 00 bc 02 00 80 d0 07 2b 00 60 ea
0x100120c0 =
  01 00 00 00 ff ff ff ff a0 86 01 00 01 28 6b ee
0x100120d0 =
  0f 00 00 00 00 00 00 00 00 44 5f 9a fe ff ff ff
0x100120e0 =
  00 00 00 c0 eb ff ff ff 97 fe 34 db 00 28 6b ee
0x100120f0 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x000]

movdqu xmm1, [rbx + 0x010]
movdqu xmm2, [rbx + 0x020]
pblendvb xmm1, xmm2
movdqu [rdi + 0x000], xmm1

movdqu xmm3, [rbx + 0x030]
blendvps xmm3, [rbx + 0x040]
movdqu [rdi + 0x010], xmm3

movdqu xmm4, [rbx + 0x050]
movdqu xmm5, [rbx + 0x060]
blendvpd xmm4, xmm5
movdqu [rdi + 0x020], xmm4

movdqu xmm6, [rbx + 0x070]
pblendw xmm6, [rbx + 0x080], 0xB2
movdqu [rdi + 0x030], xmm6

movdqu xmm7, [rbx + 0x090]
pcmpgtq xmm7, [rbx + 0x0A0]
movdqu [rdi + 0x040], xmm7

movdqu xmm8, [rbx + 0x0B0]
movdqu xmm9, [rbx + 0x0C0]
pminsb xmm8, xmm9
movdqu [rdi + 0x050], xmm8

movdqu xmm10, [rbx + 0x0D0]
pminsd xmm10, [rbx + 0x0E0]
movdqu [rdi + 0x060], xmm10

movdqu xmm11, [rbx + 0x0F0]
pminuw xmm11, [rbx + 0x100]
movdqu [rdi + 0x070], xmm11

movdqu xmm12, [rbx + 0x110]
movdqu xmm13, [rbx + 0x120]
pminud xmm12, xmm13
movdqu [rdi + 0x080], xmm12

movdqu xmm14, [rbx + 0x130]
pmaxsb xmm14, [rbx + 0x140]
movdqu [rdi + 0x090], xmm14

movdqu xmm15, [rbx + 0x150]
pmaxsd xmm15, [rbx + 0x160]
movdqu [rdi + 0x0A0], xmm15

movdqu xmm1, [rbx + 0x170]
movdqu xmm2, [rbx + 0x180]
pmaxuw xmm1, xmm2
movdqu [rdi + 0x0B0], xmm1

movdqu xmm3, [rbx + 0x190]
pmaxud xmm3, [rbx + 0x1A0]
movdqu [rdi + 0x0C0], xmm3

movdqu xmm4, [rbx + 0x1B0]
movdqu xmm5, [rbx + 0x1C0]
pmuldq xmm4, xmm5
movdqu [rdi + 0x0D0], xmm4

movdqu xmm6, [rbx + 0x1D0]
pmulld xmm6, [rbx + 0x1E0]
movdqu [rdi + 0x0E0], xmm6

pushfq
pop r14
xor r14, r15
mov [rdi + 0x0F0], r14
hlt
