; A faulting ADD-to-memory must expose the flags of the previous ADD-to-memory
; even though neither instruction checkpoints entry flags: the first ADD's
; NZCV/PF/AF are rescued into host state when its value scratch dies and the
; second ADD recovers them through its pc-map recipes.
; 0xff + 1 = 0x100: CF=0 ZF=0 SF=0 OF=0 PF=1 AF=1.

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000100 = ff 00 00 00

[init.reg]
rax = 0x10000100
rbx = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 3

[expect.reg]
rax = 0x10000100
rbx = 0
rflags = 0x216

[expect.mem]
0x10000100 = 00 01 00 00
--------
add dword [rax], 1
add dword [rbx], 1
