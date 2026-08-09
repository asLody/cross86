[init.reg]
r14 = 0x10000000
r15 = 0x10000100

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 =
 55 00 34 12 EF CD AB 89 EF CD AB 89 67 45 23 01
  01 00 00 80 01 00 00 00 00 00 00 00 00 00 00 80

[expect.mem]
0x10000000 =
  AA 00 CB ED 10 32 54 76 10 32 54 76 98 BA DC FE
  FF 00 00 80 FF FF FF FF 00 00 00 00 00 00 00 80
0x10000100 =
  AA 97 00
  CB ED 97 00
  10 32 54 76 97 00
  10 32 54 76 98 BA DC FE 97 00
  FF 97 00
  00 80 87 01
  FF FF FF FF 97 00
  00 00 00 00 00 00 00 80 87 01

--------
; LOCK NOT preserves flags and atomically flips memory in place.

mov r8d, 1
mov r9d, 2
cmp r8d, r9d
lock not byte [r14 + 0]
mov al, [r14 + 0]
mov [r15 + 0], al
lahf
movzx eax, ah
mov [r15 + 1], al
seto byte [r15 + 2]

mov r8d, 1
mov r9d, 2
cmp r8d, r9d
lock not word [r14 + 2]
mov ax, [r14 + 2]
mov [r15 + 3], ax
lahf
movzx eax, ah
mov [r15 + 5], al
seto byte [r15 + 6]

mov r8d, 1
mov r9d, 2
cmp r8d, r9d
lock not dword [r14 + 4]
mov eax, [r14 + 4]
mov [r15 + 7], eax
lahf
movzx eax, ah
mov [r15 + 11], al
seto byte [r15 + 12]

mov r8d, 1
mov r9d, 2
cmp r8d, r9d
lock not qword [r14 + 8]
mov rax, [r14 + 8]
mov [r15 + 13], rax
lahf
movzx eax, ah
mov [r15 + 21], al
seto byte [r15 + 22]

; LOCK NEG updates memory atomically and still publishes flags from the old value.

sub eax, eax
lock neg byte [r14 + 16]
mov al, [r14 + 16]
mov [r15 + 23], al
lahf
movzx eax, ah
mov [r15 + 24], al
seto byte [r15 + 25]

sub eax, eax
lock neg word [r14 + 18]
mov ax, [r14 + 18]
mov [r15 + 26], ax
lahf
movzx eax, ah
mov [r15 + 28], al
seto byte [r15 + 29]

sub eax, eax
lock neg dword [r14 + 20]
mov eax, [r14 + 20]
mov [r15 + 30], eax
lahf
movzx eax, ah
mov [r15 + 34], al
seto byte [r15 + 35]

sub eax, eax
lock neg qword [r14 + 24]
mov rax, [r14 + 24]
mov [r15 + 36], rax
lahf
movzx eax, ah
mov [r15 + 44], al
seto byte [r15 + 45]

hlt
