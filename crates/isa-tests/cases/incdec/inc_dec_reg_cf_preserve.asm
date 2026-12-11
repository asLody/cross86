[init.reg]
rax = 0x00000000000000FF
rbx = 0x0000000000000000
rcx = 0x000000000000FFFF
rdx = 0x0000000000000000
r8 = 0
r9 = 0
r10 = 0
r11 = 0

[expect.reg]
rax = 0x0000000000000000
rbx = 0x00000000000000FF
rcx = 0x0000000000000000
rdx = 0x000000000000FFFF
r8 = 0
r9 = 1
r10 = 0
r11 = 1

--------
clc
inc al
adc r8, 0

stc
dec bl
adc r9, 0

clc
inc cx
adc r10, 0

stc
dec dx
adc r11, 0

hlt
