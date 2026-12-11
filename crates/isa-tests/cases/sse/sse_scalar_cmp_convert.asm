; Legacy SSE/SSE2 scalar compare and int->fp convert coverage.
; Covers:
;   ucomiss xmm, xmmm32
;   comiss xmm, xmmm32
;   ucomisd xmm, xmmm64
;   comisd xmm, xmmm64
;   cvtsi2ss xmm, rm32
;   cvtsi2ss xmm, rm64
;   cvtsi2sd xmm, rm32
;   cvtsi2sd xmm, rm64

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10011000
rcx = 0xffffffffffffff85
rdx = 0x0000000100000000
rsp = 0x10013000
mxcsr = 0x00001f80

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 00 80 3f 00 00 00 40 00 00 c0 7f 00 00 00 00
0x10010010 =
  00 00 00 00 00 00 f0 3f 00 00 00 00 00 00 00 40
0x10010020 =
  00 00 00 00 00 00 f8 7f 00 00 00 00 00 00 00 00
0x10010040 =
  00 00 14 41 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10010050 =
  00 00 00 00 00 80 22 40 00 00 00 00 00 00 1e c0
0x10010060 = u32:0xffffffd6
0x10010068 = u64:0xffffffff00000000
0x10010070 = u32:0x00005f80
0x10010078 = u64:0x0000000001000001

[expect.mem]
0x10011000 =
  00 03 00 42 00 47 00 02 00 03 00 42 00 47 00 02
0x10011020 =
  00 00 f6 c2 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10011030 =
  00 00 28 c2 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10011040 =
  00 00 80 4f 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10011050 =
  00 00 80 cf 00 00 0c 41 00 00 f0 c0 00 00 d0 40
0x10011060 =
  00 00 00 00 00 c0 5e c0 00 00 00 00 00 00 1e c0
0x10011070 =
  00 00 00 00 00 00 45 c0 00 00 00 00 00 00 1e c0
0x10011080 =
  00 00 00 00 00 00 f0 41 00 00 00 00 00 00 1e c0
0x10011090 =
  00 00 00 00 00 00 f0 c1 00 00 00 00 00 00 1e c0
0x100110a0 =
  01 00 80 4b 00 00 0c 41 00 00 f0 c0 00 00 d0 40

--------
movss xmm0, [rbx + 0x00]
ucomiss xmm0, [rbx + 0x04]
mov eax, 0
lahf
seto al
mov [rdi + 0x00], ax

movss xmm1, [rbx + 0x00]
ucomiss xmm1, xmm1
mov eax, 0
lahf
seto al
mov [rdi + 0x02], ax

movss xmm2, [rbx + 0x00]
ucomiss xmm2, [rbx + 0x08]
mov eax, 0
lahf
seto al
mov [rdi + 0x04], ax

movss xmm3, [rbx + 0x04]
comiss xmm3, [rbx + 0x00]
mov eax, 0
lahf
seto al
mov [rdi + 0x06], ax

movsd xmm4, [rbx + 0x10]
ucomisd xmm4, [rbx + 0x18]
mov eax, 0
lahf
seto al
mov [rdi + 0x08], ax

movsd xmm5, [rbx + 0x10]
ucomisd xmm5, xmm5
mov eax, 0
lahf
seto al
mov [rdi + 0x0a], ax

movsd xmm6, [rbx + 0x10]
comisd xmm6, [rbx + 0x20]
mov eax, 0
lahf
seto al
mov [rdi + 0x0c], ax

movsd xmm7, [rbx + 0x18]
comisd xmm7, [rbx + 0x10]
mov eax, 0
lahf
seto al
mov [rdi + 0x0e], ax

movdqu xmm8, [rbx + 0x40]
cvtsi2ss xmm8, ecx
movdqu [rdi + 0x20], xmm8

movdqu xmm9, [rbx + 0x40]
cvtsi2ss xmm9, dword [rbx + 0x60]
movdqu [rdi + 0x30], xmm9

movdqu xmm10, [rbx + 0x40]
cvtsi2ss xmm10, rdx
movdqu [rdi + 0x40], xmm10

movdqu xmm11, [rbx + 0x40]
cvtsi2ss xmm11, qword [rbx + 0x68]
movdqu [rdi + 0x50], xmm11

movupd xmm12, [rbx + 0x50]
cvtsi2sd xmm12, ecx
movupd [rdi + 0x60], xmm12

movupd xmm13, [rbx + 0x50]
cvtsi2sd xmm13, dword [rbx + 0x60]
movupd [rdi + 0x70], xmm13

movupd xmm14, [rbx + 0x50]
cvtsi2sd xmm14, rdx
movupd [rdi + 0x80], xmm14

movupd xmm15, [rbx + 0x50]
cvtsi2sd xmm15, qword [rbx + 0x68]
movupd [rdi + 0x90], xmm15

movdqu xmm8, [rbx + 0x40]
ldmxcsr [rbx + 0x70]
cvtsi2ss xmm8, qword [rbx + 0x78]
movdqu [rdi + 0xa0], xmm8
hlt
