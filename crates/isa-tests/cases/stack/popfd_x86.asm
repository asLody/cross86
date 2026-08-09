; POPFD should update user-writable bits (TF/AC/ID) but preserve IF.
; Covers: popfd

@guest_mode x86
@stack

[init.reg]
rflags = 0x200

[expect.reg]
rflags = 0x240302
rsp = 0x10001000

[expect.exit]
tag = state_change

--------
push dword 0x240100
popfd
