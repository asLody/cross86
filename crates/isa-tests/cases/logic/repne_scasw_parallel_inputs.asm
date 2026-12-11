; The SCAS outputs may reuse the registers holding its address and count inputs.
; Their initial values must be copied in parallel before either output is changed.

[init.map]
0x10050000 = rw, 4096

[init.mem]
0x10050000 = 41 00 00 00

[init.reg]
rax = 0x10050000
rdi = 0xffffffffffffffff

[expect.reg]
rax = 0
rcx = 2
rdx = 0x10050000
rdi = 0x10050004
r8 = 1
--------
mov rcx, rdi
mov rdx, rax
xor eax, eax
mov rdi, rdx
repne scasw
not rcx
lea r8, [rcx - 1]
hlt
