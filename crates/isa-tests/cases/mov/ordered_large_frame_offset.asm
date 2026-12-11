; Exercise both alignment retries at repeated large-offset access sites.

[profile]
tso_mode = acqrel
precise_faults = true

[init.reg]
rax = 0x1122334455667788
rbp = 0x10000231
rcx = 2
rdx = 0
rsi = 0

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rax = 0x1122334455667788
rbp = 0x10000231
rcx = 0
rdx = 0x1122334455667788
rsi = 0x22446688aaccef10

[expect.mem]
0x10000001 = 88 77 66 55 44 33 22 11

--------
.again:
mov [rbp - 0x230], rax
mov rdx, [rbp - 0x230]
add rsi, rdx
dec ecx
jnz .again
hlt
