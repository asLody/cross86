; RDPMC must #GP when PMU counters are not exposed to the guest.
; Covers: rdpmc

[init.reg]
rax = 0x1111222233334444
rdx = 0x5555666677778888
rcx = 3

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rax = 0x1111222233334444
rdx = 0x5555666677778888
rcx = 3

--------
rdpmc
hlt
