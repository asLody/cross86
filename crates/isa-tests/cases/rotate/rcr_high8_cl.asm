; A carry rotate of a high-byte register reads and writes the containing GPR.
; Keep this as a variable-count case because that path originally lost the
; backing RAX value during register allocation.

[init.reg]
rax = 0x11223344556680aa
rcx = 1
rflags = 0x8d7

[expect.reg]
rax = 0x112233445566c0aa
rcx = 1
rflags = 0xd6
--------
rcr ah, cl
hlt
