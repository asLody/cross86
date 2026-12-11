; Test nested ENTER/LEAVE semantics in 64-bit mode.
; Covers: enterq_imm16_imm8, leaveq

@stack

[init.map]
0x20000000 = rw, 4096

[init.reg]
rsp = 0x10001ff0
rbp = 0x10001fd0
rdi = 0x20000000

[init.mem]
0x10001fc8 = u64:0x1111222233334444
0x10001fc0 = u64:0x5555666677778888

[expect.reg]
rsp = 0x10001ff0
rbp = 0x10001fd0

[expect.mem]
0x20000000 = 01 01 01 01

--------
mov rax, rbp
enter 16, 3

mov rbx, [rbp]
cmp rbx, rax
sete al
mov [rdi], al

mov rcx, 0x1111222233334444
mov rbx, [rbp - 8]
cmp rbx, rcx
sete al
mov [rdi + 1], al

mov rcx, 0x5555666677778888
mov rbx, [rbp - 16]
cmp rbx, rcx
sete al
mov [rdi + 2], al

mov rbx, [rbp - 24]
cmp rbx, rbp
sete al
mov [rdi + 3], al

leave

hlt
