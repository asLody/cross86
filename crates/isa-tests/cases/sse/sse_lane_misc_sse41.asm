; Legacy SSE4.1 lane/flags misc coverage.
; Covers:
;   ptest xmm, xmmm128
;   phminposuw xmm, xmmm128
;   pextrb/pextrd/pextrq
;   pinsrb/pinsrd/pinsrq
;   insertps xmm, xmmm32, imm8

@stack

[init.reg]
rbx = 0x10010000
rdi = 0x10012000
rsp = 0x10013000

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 =
  00 11 22 33 44 55 66 77 88 99 aa bb cc dd ee ff
0x10010010 =
  01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10010020 =
  ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff
0x10010030 =
  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10010040 =
  09 00 05 00 07 00 05 00 08 00 04 00 04 00 06 00
0x10010050 =
  aa 55 66 77 88 00 ff ee dd cc bb aa 99 00 00 00
0x10010060 =
  11 11 11 11 22 22 22 22 33 33 33 33 44 44 44 44
0x10010070 =
  a1 aa aa aa b2 bb bb bb c3 cc cc cc d4 dd dd dd
0x10010080 =
  ef be ad de be ba fe ca 0d f0 ad 0b 04 03 02 01
0x10010090 =
  78 56 34 12 00 00 00 00 00 00 00 00 00 00 00 00

[expect.mem]
0x10012000 =
  40 00 00 00 00 00 00 00
0x10012008 =
  01 00 00 00 00 00 00 00
0x10012010 =
  41 00 00 00 00 00 00 00
0x10012018 =
  04 00 05 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10012028 =
  bb 00 00 00 00 00 00 00
0x10012030 =
  cc 00 00 00 00 00 00 00
0x10012038 =
  dd
0x10012040 =
  88 99 aa bb 00 00 00 00
0x10012048 =
  44 55 66 77
0x10012050 =
  88 99 aa bb cc dd ee ff
0x10012058 =
  00 11 22 33 44 55 66 77
0x10012060 =
  00 00 00 44 00 00 00 00 00 00 aa 00 00 00 00 00
0x10012070 =
  00 cc 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10012080 =
  00 00 00 00 44 33 22 11 00 00 00 00 88 00 ff ee
0x10012090 =
  dd cc bb aa 99 00 00 00 88 77 66 55 44 33 22 11
0x100120a0 =
  00 00 00 00 c3 cc cc cc 33 33 33 33 00 00 00 00
0x100120b0 =
  ef be ad de 00 00 00 00 78 56 34 12 04 03 02 01
0x100120c0 =
  c3 cc cc cc 00 00 00 00
0x100120c8 =
  b2 bb bb bb 00 00 00 00
0x100120d0 =
  d4 dd dd dd

--------
movdqu xmm6, [rbx + 0x010]
movdqu xmm7, [rbx + 0x030]
ptest xmm7, xmm6
pushfq
pop rax
and rax, 0x8d5
mov [rdi + 0x000], rax

movdqu xmm7, [rbx + 0x020]
ptest xmm7, xmm6
pushfq
pop rax
and rax, 0x8d5
mov [rdi + 0x008], rax

ptest xmm7, [rbx + 0x030]
pushfq
pop rax
and rax, 0x8d5
mov [rdi + 0x010], rax

phminposuw xmm0, [rbx + 0x040]
movdqu [rdi + 0x018], xmm0

movdqu xmm1, [rbx + 0x000]
mov rax, -1
pextrb eax, xmm1, 11
mov [rdi + 0x028], rax

mov r8, -1
pextrb r8, xmm1, 12
mov [rdi + 0x030], r8

pextrb [rdi + 0x038], xmm1, 13

mov rcx, -1
pextrd ecx, xmm1, 2
mov [rdi + 0x040], rcx

pextrd [rdi + 0x048], xmm1, 1

mov rdx, -1
pextrq rdx, xmm1, 1
mov [rdi + 0x050], rdx

pextrq [rdi + 0x058], xmm1, 0

pxor xmm2, xmm2
mov ecx, 0x11223344
pinsrb xmm2, ecx, 3
pinsrb xmm2, [rbx + 0x050], 10
movdqu [rdi + 0x060], xmm2

pxor xmm3, xmm3
mov r9, 0x5566778899aabbcc
pinsrb xmm3, r9d, 1
movdqu [rdi + 0x070], xmm3

pxor xmm4, xmm4
mov eax, 0x11223344
pinsrd xmm4, eax, 1
pinsrd xmm4, [rbx + 0x054], 3
movdqu [rdi + 0x080], xmm4

pxor xmm5, xmm5
mov r10, 0x1122334455667788
pinsrq xmm5, r10, 1
pinsrq xmm5, [rbx + 0x058], 0
movdqu [rdi + 0x090], xmm5

movdqu xmm0, [rbx + 0x060]
movdqu xmm1, [rbx + 0x070]
insertps xmm0, xmm1, 0x99
movdqu [rdi + 0x0a0], xmm0

movdqu xmm2, [rbx + 0x080]
insertps xmm2, dword [rbx + 0x090], 0xE2
movdqu [rdi + 0x0b0], xmm2

mov rcx, -1
extractps ecx, xmm1, 2
mov [rdi + 0x0c0], rcx

mov r11, -1
extractps r11, xmm1, 1
mov [rdi + 0x0c8], r11

extractps [rdi + 0x0d0], xmm1, 3
hlt
