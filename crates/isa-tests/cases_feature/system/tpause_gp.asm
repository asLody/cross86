; TPAUSE must #GP when reserved control bits are non-zero.
; Covers: tpause_r64

[profile]
has wfxt

[init.reg]
rcx = 2
rax = 0x5566
rdx = 0x7788

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rcx = 2
rax = 0x5566
rdx = 0x7788

--------
db 0x66, 0x48, 0x0f, 0xae, 0xf1 ; tpause rcx
hlt
