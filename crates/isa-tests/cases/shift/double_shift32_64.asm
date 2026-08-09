[init.reg]
r14 = 0x10000000
r15 = 0x10000100

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 01 00 00 00 00 00 00 40 00 00 00 00 00 00 00 80 01 00 00 40 00 00 00 80

[expect.mem]
0x10000000 = 02 00 00 00 00 00 00 80 00 00 00 00 00 00 00 40 02 00 00 80 00 00 00 40
0x10000100 =
  02 00 00 00 00 00 00 00 01 00 00 00 01
  00 00 00 00 00 00 00 00 01 01 00 01 00
  02 00 00 00 00 00 00 80 00 00 01 00 01
  00 00 00 00 00 00 00 40 00 00 00 01 01
  02 00 00 00 00 00 00 80 00 00 01 00 01
  00 00 00 00 00 00 00 40 00 00 00 01 01
  02 00 00 80 00 00 00 00 00 00 01 00 01
  00 00 00 40 00 00 00 00 00 00 00 01 01
  FF FF FF FF 00 00 00 00 01 00 01 01 00
  FF FF FF FF 00 00 00 00 01 00 01 01 00
  FF FF FF FF 00 00 00 00 01 00 01 01 00
  FF FF FF FF 00 00 00 00 01 00 01 01 00
  02 00 00 80 00 00 01 00 01
  00 00 00 40 00 00 00 01 01

--------
; Keep dedicated base registers so result stores never alias the operand regs.

; SHLD r64, r64, imm8
mov rax, 0x8000000000000001
xor ebx, ebx
shld rax, rbx, 1
mov [r15 + 0], rax
setc byte [r15 + 8]
setz byte [r15 + 9]
sets byte [r15 + 10]
setp byte [r15 + 11]
seto byte [r15 + 12]

; SHRD r64, r64, imm8
mov rcx, 0x0000000000000001
mov rdx, 0x8000000000000000
shrd rcx, rdx, 1
mov [r15 + 13], rcx
setc byte [r15 + 21]
setz byte [r15 + 22]
sets byte [r15 + 23]
setp byte [r15 + 24]
seto byte [r15 + 25]

; SHLD r64, r64, CL
mov ecx, 1
mov r10, 0x4000000000000001
xor r11d, r11d
shld r10, r11, cl
mov [r15 + 26], r10
setc byte [r15 + 34]
setz byte [r15 + 35]
sets byte [r15 + 36]
setp byte [r15 + 37]
seto byte [r15 + 38]

; SHRD r64, r64, CL
mov ecx, 1
mov r12, 0x8000000000000000
xor r13d, r13d
shrd r12, r13, cl
mov [r15 + 39], r12
setc byte [r15 + 47]
setz byte [r15 + 48]
sets byte [r15 + 49]
setp byte [r15 + 50]
seto byte [r15 + 51]

; SHLD m64, r64, imm8
xor ebx, ebx
shld qword [r14 + 0], rbx, 1
mov rax, [r14 + 0]
mov [r15 + 52], rax
setc byte [r15 + 60]
setz byte [r15 + 61]
sets byte [r15 + 62]
setp byte [r15 + 63]
seto byte [r15 + 64]

; SHRD m64, r64, imm8
xor r8d, r8d
shrd qword [r14 + 8], r8, 1
mov rax, [r14 + 8]
mov [r15 + 65], rax
setc byte [r15 + 73]
setz byte [r15 + 74]
sets byte [r15 + 75]
setp byte [r15 + 76]
seto byte [r15 + 77]

; SHLD r32, r32, imm8
mov eax, 0x40000001
xor ebx, ebx
shld eax, ebx, 1
mov [r15 + 78], rax
setc byte [r15 + 86]
setz byte [r15 + 87]
sets byte [r15 + 88]
setp byte [r15 + 89]
seto byte [r15 + 90]

; SHRD r32, r32, imm8
mov edx, 0x80000000
xor eax, eax
shrd edx, eax, 1
mov [r15 + 91], rdx
setc byte [r15 + 99]
setz byte [r15 + 100]
sets byte [r15 + 101]
setp byte [r15 + 102]
seto byte [r15 + 103]

; SHLD r32, r32, imm8 with masked-zero count keeps the low 32-bit value,
; preserves flags, and still zero-extends the architectural r32 writeback.
mov r8d, 1
mov r9d, 2
cmp r8d, r9d
mov r10, 0x11223344FFFFFFFF
mov r11d, 0x12345678
shld r10d, r11d, 0
mov [r15 + 104], r10
setc byte [r15 + 112]
setz byte [r15 + 113]
sets byte [r15 + 114]
setp byte [r15 + 115]
seto byte [r15 + 116]

; SHRD r32, r32, imm8 with masked-zero count keeps the low 32-bit value,
; preserves flags, and still zero-extends the architectural r32 writeback.
mov r8d, 1
mov r9d, 2
cmp r8d, r9d
mov r12, 0x55667788FFFFFFFF
mov r13d, 0x12345678
shrd r12d, r13d, 0
mov [r15 + 117], r12
setc byte [r15 + 125]
setz byte [r15 + 126]
sets byte [r15 + 127]
setp byte [r15 + 128]
seto byte [r15 + 129]

; SHLD r32, r32, CL with masked-zero count keeps the low 32-bit value,
; preserves flags, and still zero-extends the architectural r32 writeback.
mov r8d, 1
mov r9d, 2
cmp r8d, r9d
mov ecx, 0
mov r10, 0x99AABBCCFFFFFFFF
mov r11d, 0x12345678
shld r10d, r11d, cl
mov [r15 + 130], r10
setc byte [r15 + 138]
setz byte [r15 + 139]
sets byte [r15 + 140]
setp byte [r15 + 141]
seto byte [r15 + 142]

; SHRD r32, r32, CL with masked-zero count keeps the low 32-bit value,
; preserves flags, and still zero-extends the architectural r32 writeback.
mov r8d, 1
mov r9d, 2
cmp r8d, r9d
mov ecx, 0
mov rdx, 0xDDEEFF00FFFFFFFF
mov esi, 0x12345678
shrd edx, esi, cl
mov [r15 + 143], rdx
setc byte [r15 + 151]
setz byte [r15 + 152]
sets byte [r15 + 153]
setp byte [r15 + 154]
seto byte [r15 + 155]

; SHLD m32, r32, CL
mov ecx, 1
xor r8d, r8d
shld dword [r14 + 16], r8d, cl
mov eax, [r14 + 16]
mov [r15 + 156], eax
setc byte [r15 + 160]
setz byte [r15 + 161]
sets byte [r15 + 162]
setp byte [r15 + 163]
seto byte [r15 + 164]

; SHRD m32, r32, CL
mov ecx, 1
xor r9d, r9d
shrd dword [r14 + 20], r9d, cl
mov eax, [r14 + 20]
mov [r15 + 165], eax
setc byte [r15 + 169]
setz byte [r15 + 170]
sets byte [r15 + 171]
setp byte [r15 + 172]
seto byte [r15 + 173]
hlt
