//! Generates the dense x86 opcode classification table.

mod catalog;

fn main() {
    catalog::generate();
}
