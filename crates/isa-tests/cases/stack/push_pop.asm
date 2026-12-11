; Test PUSH and POP variants.
; Covers: push_r64, pushq_imm8, pushq_imm32, pop_r64,
;         push_rm64, pop_rm64

@stack

[init.reg]
rdi = 0x10000000
rax = 0x1122334455667788
rbx = 0
rcx = 0
rdx = 0
rsi = 0

[init.mem]
; Source value for push qword [rdi]
0x10000000 = AA BB CC DD EE FF 00 11

[expect.reg]
; 5 pushes, 5 pops → RSP back to original
rsp = 0x10001000
rbx = 99
rcx = 0x1100FFEEDDCCBBAA
rdx = 0x12345678
rsi = 0x42

[expect.mem]
; Stack memory after pushes (grows downward from 0x10001000)
0x10000FF8 = u64:0x1122334455667788
0x10000FF0 = u64:0x42
0x10000FE8 = u64:0x12345678
0x10000FE0 = AA BB CC DD EE FF 00 11
0x10000FD8 = u64:99
; pop qword [rdi+0x80] receives push rax value
0x10000080 = u64:0x1122334455667788

--------
push rax
push 0x42
push 0x12345678
push qword [rdi]
push 99

pop rbx
pop rcx
pop rdx
pop rsi
pop qword [rdi + 0x80]

hlt
