; A fault before the mask still observes the complete partial-register write.
[init.reg]
r12 = 0x11223344556677d0
rsi = 8

[expect.fault]
signal = sigsegv
address = 8

[expect.reg]
r12 = 0x1122334455667706
--------
shr r12b, 5
mov rax, [rsi]
and r12d, 3
hlt
