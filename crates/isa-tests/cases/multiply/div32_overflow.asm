; Test 32-bit DIV quotient overflow: quotient must fit in EAX.
; Covers: div_rm32 overflow fault path

[init.reg]
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0x10

[expect.reg]
rax = 0
rdx = 1
r8  = 1
rflags = 0x8d7
--------
mov edx, 1
mov eax, 0
mov r8d, 1
div r8d
hlt
