[init.reg]
rcx = 0xe147ab1f059ec2c7
rsi = 0x03c8e3d53b1c1efd
rflags = 0x0000000000000a82

[expect.reg]
rsi = 0xe471ea9d8e0f7e80

--------
shl rsi, cl
hlt
