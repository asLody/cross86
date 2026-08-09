--------
ptest xmm0, [rax]
phminposuw xmm1, xmm2
pextrb eax, xmm3, 11
pextrb r8, xmm3, 12
pextrb [rax], xmm3, 13
pextrd ecx, xmm3, 2
pextrd [rax], xmm3, 1
pextrq rdx, xmm3, 1
pextrq [rax], xmm3, 0
pinsrb xmm4, ecx, 3
pinsrb xmm4, r9d, 1
pinsrb xmm4, [rax], 10
pinsrd xmm5, edx, 1
pinsrd xmm5, [rax], 3
pinsrq xmm6, r10, 1
pinsrq xmm6, [rax], 0
insertps xmm7, xmm8, 0x99
insertps xmm7, dword [rax], 0xE2
insertps xmm7, xmm8, 0x33
extractps ecx, xmm3, 2
extractps r11, xmm3, 1
extractps [rax], xmm3, 3
hlt
