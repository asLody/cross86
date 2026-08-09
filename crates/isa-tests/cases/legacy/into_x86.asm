; Test INTO in x86 mode when OF=0.
; The instruction must fall through as a true no-op and preserve guest flags.

@guest_mode x86
@stack

[init.reg]
rflags = 0x202
rsp = 0x10001000

[expect.reg]
rax = 0x0000000000000247
rbx = 0x0000000012345678
rsp = 0x0000000010001000

--------
mov bl, 0x01
sub bl, 0x01
stc
into
pushfd
pop eax
mov ebx, 0x12345678
hlt
