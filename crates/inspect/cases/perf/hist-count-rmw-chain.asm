; HIST_count_parallel histogram shape: a chain of add-to-memory increments
; whose flags are each killed by the next increment. No hot consumer reads
; any of the intermediate flags; only a later fault could observe them, and
; every intermediate state is reconstructible from its pc-map recipe. The
; chain should not spill NZCV/PF/AF to the context between increments.

movzx edi, dh
add dword [rax + 4*rdi], 1
movzx edi, dl
add dword [rcx + 4*rdi], 1
shr rdx, 16
movzx edi, dh
add dword [rax + 4*rdi], 1
movzx edi, dl
add dword [rcx + 4*rdi], 1
ret
