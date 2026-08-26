--------
bits 64
; Obfuscated thunk tables can place a prefixed indirect CALL every eight
; bytes. Following the first CALL's byte-seven continuation decodes the next
; thunk entries on the wrong instruction boundaries and speculatively absorbs
; the rest of the table.
db 0x41, 0xff, 0x15, 0, 0, 0, 0, 0
db 0x41, 0xff, 0x15, 0, 0, 0, 0, 0
db 0x41, 0xff, 0x15, 0, 0, 0, 0, 0
db 0x41, 0xff, 0x15, 0, 0, 0, 0, 0
