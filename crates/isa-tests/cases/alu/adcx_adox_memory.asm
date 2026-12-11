; Test ADCX / ADOX memory-source semantics.
; Covers: adcx_r32_rm32, adcx_r64_rm64, adox_r32_rm32, adox_r64_rm64 with memory operands.

[init.reg]
rdi = 0x10000000
rax = 0
rbx = 0
rcx = 0
r8 = 0
r9 = 0
r10 = 0
r12 = 0

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 01 00 00 00 00 00 00 00
0x10000008 = 01 00 00 00 00 00 00 00
0x10000010 = FF FF FF FF 00 00 00 00
0x10000018 = FF FF FF FF FF FF FF FF

[expect.reg]
rax = 0
rbx = 0x00000000FFFFFFFF
r8 = 0
r9 = 0xFFFFFFFFFFFFFFFF
r10 = 0
r12 = 0

[expect.mem]
0x10000020 = 01 01 01 01

--------
; ADCX reads and updates only CF.
stc
mov eax, 0xFFFFFFFE
adcx eax, dword [rdi + 0x00]
sbb ebx, ebx

stc
mov r8, 0xFFFFFFFFFFFFFFFE
adcx r8, qword [rdi + 0x08]
sbb r9, r9

; ADOX reads and updates only OF, while preserving CF.
mov edx, 0x7FFFFFFF
add edx, 1                ; OF=1
stc                       ; CF=1, OF preserved
mov r10d, 0
adox r10d, dword [rdi + 0x10]
seto byte [rdi + 0x20]
setc byte [rdi + 0x21]

mov r11, 0x7FFFFFFFFFFFFFFF
add r11, 1                ; OF=1
stc                       ; CF=1, OF preserved
mov r12, 0
adox r12, qword [rdi + 0x18]
seto byte [rdi + 0x22]
setc byte [rdi + 0x23]

hlt
