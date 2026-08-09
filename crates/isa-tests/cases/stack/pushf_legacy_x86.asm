; Test legacy-width PUSHF encodings without relying on extra memory ops.
; Covers: pushfw, pushfd

@guest_mode x86
@stack

[init.reg]
rsp = 0x10001000
rflags = 0x200

[expect.reg]
rax = 0x0000000000000203
rcx = 0x0000000000000202
rdx = 0x0000000000000602
rsp = 0x0000000010001000
rflags = 0x0000000000000202

--------
stc
pushfw
pop ax

clc
pushfd
pop ecx

std
pushfd
pop edx
cld

hlt
