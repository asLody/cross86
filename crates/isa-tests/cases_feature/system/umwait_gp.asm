; UMWAIT must #GP when reserved control bits are non-zero.
; Covers: umwait_r64

[profile]
has wfxt

[init.reg]
rcx = 2
rax = 0x1122
rdx = 0x3344

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rcx = 2
rax = 0x1122
rdx = 0x3344

--------
db 0xf2, 0x48, 0x0f, 0xae, 0xf1 ; umwait rcx
hlt
