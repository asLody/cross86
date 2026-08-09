; Long-mode FS/GS segment-stack coverage.
; Covers:
;   pushq/popq fs/gs

@stack

[init.reg]
rdi = 0x10010000
rsp = 0x10001000
fs = 0x1357
gs = 0x2468

[init.map]
0x10010000 = rw, 4096

[expect.reg]
rsp = 0x0000000010001000
fs = 0x0000000000004444
gs = 0x0000000000008888
rbx = 0x1122334455667788
rcx = 0x8877665544332211

[expect.mem]
0x10010000 =
  68 24 00 00 00 00 00 00
  57 13 00 00 00 00 00 00

--------
push fs
push gs
mov rax, [rsp]
mov [rdi + 0x00], rax
mov rax, [rsp + 8]
mov [rdi + 0x08], rax
add rsp, 16

mov rax, 0x1111222233334444
push rax
pop fs
mov rbx, 0x1122334455667788

mov rax, 0x5555666677778888
push rax
pop gs
mov rcx, 0x8877665544332211

hlt
