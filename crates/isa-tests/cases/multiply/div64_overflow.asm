; Test 64-bit DIV helper overflow: quotient must fit in RAX.
; Covers: div_rm64 slow-path helper fault propagation

[init.reg]
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0x0f

[expect.reg]
rax = 0
rdx = 1
rbx = 1
rflags = 0x8d7
--------
mov rdx, 1
mov rax, 0
mov rbx, 1
div rbx
hlt
