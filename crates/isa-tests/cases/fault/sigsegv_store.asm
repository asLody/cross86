[init.reg]
rax = 0
rbx = 0x42
rcx = 0xAAAA
rdx = 0xBBBB
rsi = 0xCCCC
rdi = 0xDDDD

[expect.fault]
signal = sigsegv
address = 0
rip = 0

[expect.reg]
rax = 0
rbx = 0x42
rcx = 0xAAAA
rdx = 0xBBBB
rsi = 0xCCCC
rdi = 0xDDDD
--------
mov [rax], rbx
