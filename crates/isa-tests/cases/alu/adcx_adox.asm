; Test ADCX / ADOX (32-bit and 64-bit).
; Covers: adcx_r32_rm32, adcx_r64_rm64, adox_r32_rm32, adox_r64_rm64

[init.reg]
rax = 0
rbx = 0
rcx = 0
rdx = 0
r8 = 0
r9 = 0
r10 = 0
r11 = 0
r12 = 0
r13 = 0

[expect.reg]
rax = 0
rcx = 0x00000000FFFFFFFF
rdx = 0xFFFFFFFFFFFFFFFF
r9 = 1
r12 = 13

--------
; ADCX reads CF only.
stc
mov eax, 0xFFFFFFFF
mov ebx, 0
adcx eax, ebx
sbb ecx, ecx              ; CF from ADCX -> 0xFFFFFFFF

stc
mov rax, -1
mov rbx, 0
adcx rax, rbx
sbb rdx, rdx              ; CF from ADCX -> -1

; ADOX reads OF only.
mov r8d, 0x7FFFFFFF
add r8d, 1                ; OF=1
mov r9d, 0
mov r10d, 0
adox r9d, r10d            ; 0 + 0 + OF = 1

mov r11, 0x7FFFFFFFFFFFFFFF
add r11, 1                ; OF=1
mov r12, 5
mov r13, 7
adox r12, r13             ; 5 + 7 + OF = 13

hlt
