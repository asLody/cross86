; AVX VEX.128 logical, movmsk, and scalar compare coverage.
; Covers:
;   vandps/vandpd/vandnps/vandnpd/vorps/vorpd/vxorps/vxorpd
;   vmovmskps r32/r64, xmm
;   vmovmskpd r32/r64, xmm
;   vucomiss/vcomiss/vucomisd/vcomisd

@stack

[profile]
has avx

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 80 3f 00 00 00 40 00 00 c0 7f 00 00 00 00
0x10010010 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 00 40
0x10010020 =
  ff 00 ff 00 ff 00 ff 00 ff 00 ff 00 ff 00 ff 00
0x10010030 =
  0f 0f 0f 0f f0 f0 f0 f0 aa aa aa aa 55 55 55 55
0x10010040 =
  00 00 00 80 ff ff ff 7f ff ff ff ff 01 00 00 00
0x10010050 =
  00 00 00 00 00 00 00 80 00 00 00 00 00 00 00 7f

[expect.mem]
0x10011000 =
  0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55 00
0x10011010 =
  0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55 00
0x10011020 =
  00 0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55
0x10011030 =
  00 0f 00 0f 00 f0 00 f0 00 aa 00 aa 00 55 00 55
0x10011040 =
  ff 0f ff 0f ff f0 ff f0 ff aa ff aa ff 55 ff 55
0x10011050 =
  ff 0f ff 0f ff f0 ff f0 ff aa ff aa ff 55 ff 55
0x10011060 =
  f0 0f f0 0f 0f f0 0f f0 55 aa 55 aa aa 55 aa 55
0x10011070 =
  f0 0f f0 0f 0f f0 0f f0 55 aa 55 aa aa 55 aa 55
0x10011080 = u32:0x00000005
0x10011088 = u64:0x0000000000000005
0x10011090 = u32:0x00000001
0x10011098 = u64:0x0000000000000001
0x100110a0 = 00 03 00 47 00 42 00 02

--------
movaps xmm1, [rbx + 0x20]
movaps xmm2, [rbx + 0x30]
vandps xmm0, xmm1, xmm2
movdqu [rdi + 0x00], xmm0

movapd xmm4, [rbx + 0x20]
vandpd xmm3, xmm4, [rbx + 0x30]
movdqu [rdi + 0x10], xmm3

movaps xmm6, [rbx + 0x20]
movaps xmm7, [rbx + 0x30]
vandnps xmm5, xmm6, xmm7
movdqu [rdi + 0x20], xmm5

movapd xmm9, [rbx + 0x20]
vandnpd xmm8, xmm9, [rbx + 0x30]
movdqu [rdi + 0x30], xmm8

movaps xmm11, [rbx + 0x20]
movaps xmm12, [rbx + 0x30]
vorps xmm10, xmm11, xmm12
movdqu [rdi + 0x40], xmm10

movapd xmm14, [rbx + 0x20]
vorpd xmm13, xmm14, [rbx + 0x30]
movdqu [rdi + 0x50], xmm13

movaps xmm1, [rbx + 0x20]
movaps xmm2, [rbx + 0x30]
vxorps xmm15, xmm1, xmm2
movdqu [rdi + 0x60], xmm15

movapd xmm4, [rbx + 0x20]
vxorpd xmm3, xmm4, [rbx + 0x30]
movdqu [rdi + 0x70], xmm3

movaps xmm6, [rbx + 0x40]
vmovmskps eax, xmm6
mov [rdi + 0x80], eax
vmovmskps rax, xmm6
mov [rdi + 0x88], rax

movaps xmm7, [rbx + 0x50]
vmovmskpd ecx, xmm7
mov [rdi + 0x90], ecx
vmovmskpd rax, xmm7
mov [rdi + 0x98], rax

movss xmm0, [rbx + 0x00]
vucomiss xmm0, [rbx + 0x04]
mov eax, 0
lahf
seto al
mov [rdi + 0xa0], ax

movss xmm1, [rbx + 0x00]
vcomiss xmm1, [rbx + 0x08]
mov eax, 0
lahf
seto al
mov [rdi + 0xa2], ax

movsd xmm2, [rbx + 0x10]
vucomisd xmm2, xmm2
mov eax, 0
lahf
seto al
mov [rdi + 0xa4], ax

movsd xmm3, [rbx + 0x18]
vcomisd xmm3, [rbx + 0x10]
mov eax, 0
lahf
seto al
mov [rdi + 0xa6], ax

hlt
