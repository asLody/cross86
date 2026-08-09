; POPFW should update TF but preserve IF in user mode.
; Covers: popfw

@guest_mode x86
@stack

[init.reg]
rflags = 0x200

[expect.reg]
rflags = 0x302
rsp = 0x10001000

[expect.exit]
tag = state_change

--------
push word 0x100
popfw
