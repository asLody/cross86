; Legacy SSE2 packed multiply / reduction / mask coverage.
; Covers:
;   pmullw/pmulhuw/pmulhw xmm, xmmm128
;   pmaddwd xmm, xmmm128
;   psadbw xmm, xmmm128
;   pmovmskb r32/r64, xmm

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  02 00 ff ff 34 12 00 80 ff 7f ff 00 00 ff 57 13
0x10010010 =
  03 00 02 00 10 00 02 00 ff ff 01 01 02 00 68 24
0x10010020 =
  ff ff 00 80 34 12 dc fe ff 00 00 ff aa aa 11 11
0x10010030 =
  02 00 03 00 00 10 02 01 ff ff ff 00 55 55 22 22
0x10010040 =
  ff ff 00 80 34 12 cc ed 00 40 00 c0 ff 7f 01 80
0x10010050 =
  02 00 ff ff 10 00 fe ff ff 7f 00 80 02 00 02 00
0x10010060 =
  01 00 ff ff 34 12 cc ed ff 7f 00 80 00 01 00 ff
0x10010070 =
  02 00 03 00 f0 ff 20 00 02 00 ff ff 01 01 ff 7f
0x10010080 =
  00 10 20 30 40 50 60 70 80 90 a0 b0 c0 d0 e0 f0
0x10010090 =
  08 18 28 38 48 58 68 78 f0 e0 d0 c0 b0 a0 90 80
0x100100a0 =
  80 00 ff 7f 81 01 aa 2a c0 40 fe 7e 99 19 55 d5

[expect.mem]
0x10011000 =
  06 00 fe ff 40 23 00 00 01 80 ff ff 00 fe 58 17
0x10011010 =
  01 00 01 00 23 01 00 01 fe 00 fe 00 e3 38 46 02
0x10011020 =
  ff ff 00 00 01 00 00 00 ff 1f 00 20 00 00 ff ff
0x10011030 =
  ff ff ff ff 40 96 fc ff fe 7f 01 00 00 02 81 ff
0x10011040 =
  40 00 00 00 00 00 00 00 00 02 00 00 00 00 00 00
0x10011050 = u64:0x0000000000009555
0x10011058 = u64:0x0000000000009555
0x10011060 = u64:0x0000000000000000

--------
mov eax, 1
sub eax, 2
pushfq
pop r15

movdqu xmm0, [rbx + 0x00]
pmullw xmm0, [rbx + 0x10]
movdqu [rdi + 0x000], xmm0

movdqu xmm1, [rbx + 0x20]
pmulhuw xmm1, [rbx + 0x30]
movdqu [rdi + 0x010], xmm1

movdqu xmm2, [rbx + 0x40]
pmulhw xmm2, [rbx + 0x50]
movdqu [rdi + 0x020], xmm2

movdqu xmm3, [rbx + 0x60]
pmaddwd xmm3, [rbx + 0x70]
movdqu [rdi + 0x030], xmm3

movdqu xmm4, [rbx + 0x80]
psadbw xmm4, [rbx + 0x90]
movdqu [rdi + 0x040], xmm4

movdqu xmm5, [rbx + 0xA0]
pmovmskb eax, xmm5
mov [rdi + 0x050], rax
    pmovmskb r8d, xmm5
    mov [rdi + 0x058], r8

pushfq
pop r14
xor r14, r15
mov [rdi + 0x060], r14
hlt
