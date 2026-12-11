; MXCSR architectural state load/store in legacy mode.
; Covers:
;   ldmxcsr m32
;   stmxcsr m32

@guest_mode x86
@stack

[init.reg]
rbx = 0x10010000
rsp = 0x10001000
mxcsr = 0x00001f80

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010000 = u32:0x00009fc0

[expect.reg]
mxcsr = 0x00009fc0
rax = 0x0000000000009fc0

[expect.mem]
0x10010004 = u32:0x00009fc0

--------
ldmxcsr [ebx]
stmxcsr [ebx + 4]
mov eax, [ebx + 4]
hlt
