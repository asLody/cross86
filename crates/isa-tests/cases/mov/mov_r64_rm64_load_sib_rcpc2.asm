[profile]
tso_mode = acqrel
precise_faults = true
has rcpc2

[init.reg]
rdi = 0x10000000
rsi = 3
rax = 0

[init.map]
0x10000000 = rw, 64

[init.mem]
0x10000014 = 0d f0 0d d0 be ba fe ca

[expect.reg]
rax = 0xcafebabed00df00d
--------
mov rax, [rdi + rsi*4 + 8]
hlt
