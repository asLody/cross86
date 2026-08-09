; Architectural visible segment-selector state.
; Covers: mov_rm16_sreg, mov_r32m16_sreg, mov_r64m16_sreg,
;         mov_sreg_rm16, mov_sreg_r32m16, mov_sreg_r64m16

@stack

[init.reg]
rdi = 0x10010000
ds = 0x1357
es = 0x2468
fs = 0xaaaa
gs = 0xbbbb

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010020 = ef be

[expect.reg]
ds = 0x000000000000beef
es = 0x0000000000002468
fs = 0x0000000000005678
gs = 0x0000000000006789

[expect.mem]
0x10010000 =
  57 13 68 24 00 00 00 00
  57 13 00 00 00 00 00 00
  ef be 78 56 00 00 00 00
  89 67 00 00 00 00 00 00

--------
mov ax, ds
mov [rdi + 0x00], ax

mov eax, es
mov [rdi + 0x02], eax

mov rax, ds
mov [rdi + 0x08], rax

mov ds, word [rdi + 0x20]
mov eax, 0x12345678
mov fs, eax
mov rax, 0xABCDEF0123456789
mov gs, rax

mov ax, ds
mov [rdi + 0x10], ax
mov eax, fs
mov [rdi + 0x12], eax
mov rax, gs
mov [rdi + 0x18], rax

hlt
