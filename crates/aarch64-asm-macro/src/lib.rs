use proc_macro::TokenStream;

mod codegen;
mod parse;

#[proc_macro]
pub fn jit(input: TokenStream) -> TokenStream {
    match codegen::expand(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}
