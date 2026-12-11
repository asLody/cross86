[init.reg]
rax = 0xff
rdx = 0
rbx = 0x55
r8 = 0x55
rflags = 0xa97

[expect.reg]
rbx = 0
r8 = 0x55
--------
mul dl
jb L1
setb bl
L1:
mov eax, 0xff
xor edx, edx
mul dl
jb L2
adc r8d, 0
L2:
hlt
