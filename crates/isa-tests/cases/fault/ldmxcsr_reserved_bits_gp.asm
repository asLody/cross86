; LDMXCSR must #GP when reserved high bits are non-zero.
; Covers:
;   ldmxcsr m32

@stack

[init.reg]
rbx = 0x10010000
rsp = 0x10001000
mxcsr = 0x00001f80

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010000 = u32:0xdead1f80

[expect.fault]
signal = sigsegv
trap = gp
error_code = 0
rip = 0

[expect.reg]
mxcsr = 0x00001f80

--------
ldmxcsr [rbx]
hlt
