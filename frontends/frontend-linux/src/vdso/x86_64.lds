SECTIONS {
  . = SIZEOF_HEADERS;
  .hash : { *(.hash) } :text
  .gnu.hash : { *(.gnu.hash) }
  .dynsym : { *(.dynsym) }
  .dynstr : { *(.dynstr) }
  .gnu.version : { *(.gnu.version) }
  .gnu.version_d : { *(.gnu.version_d) }
  .dynamic : { *(.dynamic) } :text :dynamic
  .text : { *(.text*) } :text
  .rodata : { *(.rodata*) } :text

  /DISCARD/ : {
    *(.note)
    *(.note.gnu.property)
    *(.eh_frame_hdr)
    *(.eh_frame)
    *(.symtab)
    *(.strtab)
    *(.shstrtab)
    *(.comment)
  }
}

PHDRS {
  text PT_LOAD FLAGS(4 | 1) FILEHDR PHDRS;
  dynamic PT_DYNAMIC FLAGS(4);
}
