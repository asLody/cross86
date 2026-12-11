; Test ENTER level masking in 64-bit mode.
; Covers: enterq_imm16_imm8 with imm8 values masked by 0x1f

@stack

[init.map]
0x20000000 = rw, 4096

[init.reg]
rsp = 0x10001f00
rbp = 0x10001e80
rdi = 0x20000000

[expect.reg]
rsp = 0x10001f00
rbp = 0x10001e80

[expect.mem]
0x20000000 = 01 01

--------
mov rax, rbp
enter 0, 33

mov rbx, [rbp]
cmp rbx, rax
sete al
mov [rdi], al

mov rbx, [rbp - 8]
cmp rbx, rbp
sete al
mov [rdi + 1], al

leave

hlt
