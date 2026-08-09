; Fault on the 3rd instruction of a 5-instruction block.
; Instructions after the fault must not execute.

[init.reg]
rax = 1
rbx = 2
rcx = 3
rdx = 0
rsi = 5

[expect.fault]
signal = sigsegv
address = 0
rip = 6

[expect.reg]
rax = 2
rbx = 3
rcx = 3
rdx = 0
rsi = 5
--------
mov rax, rbx
mov rbx, rcx
mov [rdx], rax
mov rcx, rsi
mov rsi, rax
