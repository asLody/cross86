[init.reg]
rax = 0
rbx = 0x42
rcx = 0x100

@check_all

[expect.fault]
signal = sigsegv
address = 0x42

[expect.reg]
rax = 0x100
--------
mov rax, rcx
mov [rbx], rax
