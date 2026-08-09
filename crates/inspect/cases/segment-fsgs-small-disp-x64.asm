bits = 64

--------
mov al, [fs:-1]
mov ax, [fs:-2]
mov eax, [fs:-4]
mov rax, [fs:-8]
mov [fs:-1], al
mov [fs:-2], ax
mov [fs:-4], eax
mov [fs:-8], rax
