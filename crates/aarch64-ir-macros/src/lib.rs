//! Operation-definition DSL for the semantic IR crate.

use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{Attribute, Ident, Result, Token, Type, parenthesized};

struct OpSet {
    ops: Vec<Op>,
}

struct Op {
    attrs: Vec<Attribute>,
    name: Ident,
    operands: Vec<ValueSpec>,
    results: Vec<ValueSpec>,
}

struct ValueSpec {
    name: Ident,
    ty: Option<Ident>,
}

struct Aux {
    name: Ident,
    ty: Type,
}

struct Coalesce {
    result: Ident,
    operand: Ident,
}

struct TypeVariable {
    name: Ident,
    types: Vec<Ident>,
}

struct BuilderExpansion {
    operand_struct: Option<proc_macro2::TokenStream>,
    method: proc_macro2::TokenStream,
}

// `&mut self` occupies the seventh conventional method parameter.
const MAX_FLAT_BUILDER_PARAMETERS: usize = 6;

impl Parse for Aux {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        Ok(Self {
            name: input.parse()?,
            ty: {
                input.parse::<Token![:]>()?;
                input.parse()?
            },
        })
    }
}

impl Parse for ValueSpec {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let name = input.parse()?;
        let ty = if input.peek(Token![:]) {
            input.parse::<Token![:]>()?;
            Some(input.parse()?)
        } else {
            None
        };
        Ok(Self { name, ty })
    }
}

impl Parse for Coalesce {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let result = input.parse()?;
        input.parse::<Token![:]>()?;
        let operand = input.parse()?;
        Ok(Self { result, operand })
    }
}

impl Parse for TypeVariable {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![:]>()?;
        let mut types = vec![input.parse()?];
        while input.peek(Token![|]) {
            input.parse::<Token![|]>()?;
            types.push(input.parse()?);
        }
        Ok(Self { name, types })
    }
}

impl Parse for OpSet {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let mut ops = Vec::new();
        while !input.is_empty() {
            let attrs = Attribute::parse_outer(input)?;
            let name = input.parse()?;
            let operand_content;
            parenthesized!(operand_content in input);
            let operands = Punctuated::<ValueSpec, Token![,]>::parse_terminated(&operand_content)?
                .into_iter()
                .collect();
            input.parse::<Token![->]>()?;
            let result_content;
            parenthesized!(result_content in input);
            let results = Punctuated::<ValueSpec, Token![,]>::parse_terminated(&result_content)?
                .into_iter()
                .collect();
            input.parse::<Token![;]>()?;
            ops.push(Op {
                attrs,
                name,
                operands,
                results,
            });
        }
        Ok(Self { ops })
    }
}

#[proc_macro]
/// Defines opcodes, signatures, properties, and typed builder methods.
pub fn define_ops(input: TokenStream) -> TokenStream {
    let ops = syn::parse_macro_input!(input as OpSet);
    expand_ops(ops)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn expand_ops(input: OpSet) -> Result<proc_macro2::TokenStream> {
    let variants = input.ops.iter().map(|op| &op.name);
    let all_variants = input.ops.iter().map(|op| {
        let name = &op.name;
        quote!(Self::#name)
    });
    let names = input.ops.iter().map(|op| {
        let name = &op.name;
        let text = to_snake_case(&name.to_string());
        quote!(Self::#name => #text)
    });
    let type_schemes = input
        .ops
        .iter()
        .enumerate()
        .map(|(index, op)| {
            let name = format_ident!("TYPE_SCHEME_{index}");
            Ok((name, type_scheme(op)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let type_scheme_constants = type_schemes
        .iter()
        .map(|(name, scheme)| quote!(const #name: TypeScheme = #scheme;));
    let signatures = input
        .ops
        .iter()
        .zip(&type_schemes)
        .map(|(op, (type_scheme, _))| {
            let name = &op.name;
            let operands = u8::try_from(op.operands.len())
                .map_err(|_| syn::Error::new_spanned(name, "too many operands"))?;
            let results = u8::try_from(op.results.len())
                .map_err(|_| syn::Error::new_spanned(name, "too many results"))?;
            let properties = properties(op)?;
            let late_uses = late_use_mask(op)?;
            let coalesced_operands = coalesced_operands(op)?;
            let variadic = op.attrs.iter().any(|attr| attr.path().is_ident("variadic"));
            let _ = name;
            Ok(quote! {
                OpSignature::new(
                    #operands,
                    #results,
                    #variadic,
                    #properties,
                    #late_uses,
                    #coalesced_operands,
                    Self::#type_scheme,
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let property_values = input
        .ops
        .iter()
        .map(properties)
        .collect::<Result<Vec<_>>>()?;
    let late_use_values = input
        .ops
        .iter()
        .map(late_use_mask)
        .collect::<Result<Vec<_>>>()?;
    let coalesced_values = input
        .ops
        .iter()
        .map(coalesced_operands)
        .collect::<Result<Vec<_>>>()?;
    let builders = input
        .ops
        .iter()
        .filter(|op| !op.attrs.iter().any(|attr| attr.path().is_ident("variadic")))
        .map(builder)
        .collect::<Result<Vec<_>>>()?;
    let operand_structs = builders
        .iter()
        .filter_map(|builder| builder.operand_struct.as_ref());
    let builder_methods = builders.iter().map(|builder| &builder.method);

    Ok(quote! {
        #(#operand_structs)*

        #[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
        #[repr(u16)]
        pub enum Opcode {
            #(#variants),*
        }

        impl Opcode {
            #(#type_scheme_constants)*

            pub const ALL: &'static [Self] = &[#(#all_variants),*];
            pub const COUNT: usize = Self::ALL.len();

            #[must_use]
            #[inline]
            pub const fn name(self) -> &'static str {
                match self {
                    #(#names),*
                }
            }

            /// Signatures in opcode order, so a lookup is an index rather than
            /// a branch over every opcode. The pipeline consults this on each
            /// instruction it visits.
            const SIGNATURES: &'static [OpSignature] = &[#(#signatures),*];
            const PROPERTIES: &'static [OpProperties] = &[#(#property_values),*];
            const LATE_USES: &'static [u16] = &[#(#late_use_values),*];
            const COALESCED_OPERANDS: &'static [u64] = &[#(#coalesced_values),*];

            #[must_use]
            #[inline]
            pub const fn signature(self) -> OpSignature {
                Self::SIGNATURES[self as usize]
            }

            #[must_use]
            #[inline]
            pub const fn properties(self) -> OpProperties {
                Self::PROPERTIES[self as usize]
            }

            #[must_use]
            #[inline]
            pub const fn late_uses(self) -> u16 {
                Self::LATE_USES[self as usize]
            }

            #[must_use]
            #[inline]
            pub const fn coalesced_operand(self, result: u8) -> Option<u8> {
                if result >= 8 {
                    return None;
                }
                let encoded =
                    ((Self::COALESCED_OPERANDS[self as usize] >> (result * 8)) & 0xff)
                        as u8;
                if encoded == 0 {
                    None
                } else {
                    Some(encoded - 1)
                }
            }
        }

        impl<'a> crate::builder::BlockBuilder<'a, crate::builder::Open> {
            #(#builder_methods)*
        }
    })
}

fn type_scheme(op: &Op) -> Result<proc_macro2::TokenStream> {
    let variables = type_variables(op)?;
    let typed = op
        .operands
        .iter()
        .chain(&op.results)
        .any(|value| value.ty.is_some());
    if !typed && variables.is_empty() {
        return Ok(quote!(TypeScheme::NONE));
    }
    if op.attrs.iter().any(|attr| attr.path().is_ident("variadic")) {
        return Err(syn::Error::new_spanned(
            &op.name,
            "variadic operations cannot have a type scheme",
        ));
    }

    let operands = op
        .operands
        .iter()
        .map(|value| type_pattern(value, &variables))
        .collect::<Result<Vec<_>>>()?;
    let results = op
        .results
        .iter()
        .map(|value| type_pattern(value, &variables))
        .collect::<Result<Vec<_>>>()?;
    Ok(quote!(TypeScheme::new(
        &[#(#operands),*],
        &[#(#results),*],
    )))
}

fn type_variables(op: &Op) -> Result<Vec<TypeVariable>> {
    let mut variables = Vec::<TypeVariable>::new();
    for attr in op
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("typevar"))
    {
        let variable = attr.parse_args::<TypeVariable>()?;
        if variables
            .iter()
            .any(|candidate| candidate.name == variable.name)
        {
            return Err(syn::Error::new_spanned(
                &variable.name,
                "duplicate type variable",
            ));
        }
        if variables.len() >= 8 {
            return Err(syn::Error::new_spanned(
                attr,
                "an operation can declare at most eight type variables",
            ));
        }
        if variable.types.is_empty() {
            return Err(syn::Error::new_spanned(
                attr,
                "a type variable requires at least one allowed type",
            ));
        }
        variables.push(variable);
    }
    for variable in &variables {
        let used = op
            .operands
            .iter()
            .chain(&op.results)
            .any(|value| value.ty.as_ref() == Some(&variable.name));
        if !used {
            return Err(syn::Error::new_spanned(
                &variable.name,
                "unused type variable",
            ));
        }
    }
    Ok(variables)
}

fn type_pattern(value: &ValueSpec, variables: &[TypeVariable]) -> Result<proc_macro2::TokenStream> {
    let Some(ty) = &value.ty else {
        return Ok(quote!(TypePattern::ANY));
    };
    let Some((variable, declaration)) = variables
        .iter()
        .enumerate()
        .find(|(_, variable)| variable.name == *ty)
    else {
        return Ok(quote!(TypePattern::exact(crate::Type::#ty)));
    };
    let variable = u8::try_from(variable)
        .map_err(|_| syn::Error::new_spanned(ty, "type variable index does not fit"))?;
    let allowed = declaration.types.iter().fold(
        quote!(TypeSet::EMPTY),
        |set, ty| quote!(#set.with(crate::Type::#ty)),
    );
    Ok(quote!(TypePattern::variable(#variable, #allowed)))
}

fn properties(op: &Op) -> Result<proc_macro2::TokenStream> {
    let mut properties = Vec::new();
    for attr in &op.attrs {
        let Some(name) = attr.path().get_ident().map(Ident::to_string) else {
            return Err(syn::Error::new_spanned(
                attr,
                "expected a simple op property",
            ));
        };
        match name.as_str() {
            "pure" => properties.push(quote!(OpProperties::PURE)),
            "commutative" => properties.push(quote!(OpProperties::COMMUTATIVE)),
            "reads_memory" => properties.push(quote!(OpProperties::READS_MEMORY)),
            "writes_memory" => properties.push(quote!(OpProperties::WRITES_MEMORY)),
            "faultable" => properties.push(quote!(OpProperties::MAY_FAULT)),
            "barrier" => properties.push(quote!(OpProperties::BARRIER)),
            "state" => properties.push(quote!(OpProperties::STATE)),
            "fp" => properties.push(quote!(OpProperties::FLOATING_POINT)),
            "clobbers_nzcv" => properties.push(quote!(OpProperties::CLOBBERS_NZCV)),
            "implicit_nzcv_clobber" => {
                properties.push(quote!(OpProperties::IMPLICIT_NZCV_CLOBBER));
            }
            "fault_early_clobber" => {
                properties.push(quote!(OpProperties::FAULT_EARLY_CLOBBER));
            }
            "fault_preserves_coalesced_inputs" => {
                properties.push(quote!(OpProperties::FAULT_PRESERVES_COALESCED_INPUTS));
            }
            "aux" | "coalesce" | "late_use" | "typevar" | "variadic" => {}
            _ => {
                return Err(syn::Error::new_spanned(
                    attr,
                    format!("unknown op property `{name}`"),
                ));
            }
        }
    }
    Ok(properties.into_iter().fold(
        quote!(OpProperties::NONE),
        |value, property| quote!(#value.union(#property)),
    ))
}

fn late_use_mask(op: &Op) -> Result<u16> {
    let mut mask = 0_u16;
    for attr in op
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("late_use"))
    {
        let operands = attr.parse_args_with(Punctuated::<Ident, Token![,]>::parse_terminated)?;
        if operands.is_empty() {
            return Err(syn::Error::new_spanned(
                attr,
                "late_use requires an operand",
            ));
        }
        for operand in operands {
            let index = op
                .operands
                .iter()
                .position(|candidate| candidate.name == operand)
                .ok_or_else(|| {
                    syn::Error::new_spanned(
                        &operand,
                        format!("`{operand}` is not an operand of `{}`", op.name),
                    )
                })?;
            let bit = 1_u16
                .checked_shl(index as u32)
                .ok_or_else(|| syn::Error::new_spanned(&operand, "too many operands"))?;
            if mask & bit != 0 {
                return Err(syn::Error::new_spanned(
                    &operand,
                    "duplicate late-use operand",
                ));
            }
            mask |= bit;
        }
    }
    Ok(mask)
}

fn coalesced_operands(op: &Op) -> Result<u64> {
    let affinities = coalesced_operand_indices(op)?;
    let mut encoded = 0_u64;
    for (result, operand) in affinities.into_iter().enumerate() {
        let Some(operand) = operand else {
            continue;
        };
        encoded |= (operand as u64 + 1) << (result * 8);
    }
    Ok(encoded)
}

fn coalesced_operand_indices(op: &Op) -> Result<Vec<Option<usize>>> {
    let mut affinities = vec![None; op.results.len()];
    for attr in op
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("coalesce"))
    {
        let pairs = attr.parse_args_with(Punctuated::<Coalesce, Token![,]>::parse_terminated)?;
        if pairs.is_empty() {
            return Err(syn::Error::new_spanned(
                attr,
                "coalesce requires a result and operand",
            ));
        }
        for pair in pairs {
            let result = op
                .results
                .iter()
                .position(|candidate| candidate.name == pair.result)
                .ok_or_else(|| {
                    syn::Error::new_spanned(
                        &pair.result,
                        format!("`{}` is not a result of `{}`", pair.result, op.name),
                    )
                })?;
            let operand = op
                .operands
                .iter()
                .position(|candidate| candidate.name == pair.operand)
                .ok_or_else(|| {
                    syn::Error::new_spanned(
                        &pair.operand,
                        format!("`{}` is not an operand of `{}`", pair.operand, op.name),
                    )
                })?;
            if result >= 8 || operand >= u8::MAX as usize {
                return Err(syn::Error::new_spanned(
                    attr,
                    "coalesced operand is outside the encodable range",
                ));
            }
            if affinities[result].is_some() {
                return Err(syn::Error::new_spanned(
                    &pair.result,
                    "result already has a coalesced operand",
                ));
            }
            affinities[result] = Some(operand);
        }
    }
    Ok(affinities)
}

fn builder(op: &Op) -> Result<BuilderExpansion> {
    let variant = &op.name;
    let method = format_ident!(
        "{}",
        to_snake_case(&variant.to_string()),
        span = Span::call_site()
    );
    let operands = op
        .operands
        .iter()
        .map(|operand| &operand.name)
        .collect::<Vec<_>>();
    let operand_count = op.operands.len();
    let result_count = op.results.len();
    let variables = type_variables(op)?;
    let result_sources = op
        .results
        .iter()
        .map(|result| {
            let Some(ty) = &result.ty else {
                return None;
            };
            if variables.iter().any(|variable| variable.name == *ty) {
                let operand = op
                    .operands
                    .iter()
                    .find(|operand| operand.ty.as_ref() == Some(ty))?;
                let operand = &operand.name;
                Some(quote! {
                    self.owner
                        .value_type(#operand)
                        .ok_or(crate::BuildError::InvalidValue(#operand))?
                })
            } else {
                Some(quote!(crate::Type::#ty))
            }
        })
        .collect::<Vec<_>>();
    let explicit_result_count = result_sources
        .iter()
        .filter(|source| source.is_none())
        .count();
    let result_parameter = match explicit_result_count {
        0 => None,
        1 => Some(quote!(result_type: crate::Type)),
        count => {
            let count = syn::Index::from(count);
            Some(quote!(result_types: [crate::Type; #count]))
        }
    };
    let mut explicit_result = 0_usize;
    let resolved_result_types = result_sources
        .into_iter()
        .map(|source| {
            source.unwrap_or_else(|| {
                let index = explicit_result;
                explicit_result += 1;
                if explicit_result_count == 1 {
                    quote!(result_type)
                } else {
                    let index = syn::Index::from(index);
                    quote!(result_types[#index])
                }
            })
        })
        .collect::<Vec<_>>();
    let aux = aux(op)?;
    let aux_value = aux.as_ref().map_or_else(
        || quote!(0),
        |aux| {
            let name = &aux.name;
            quote!(crate::op::AuxValue::encode(#name))
        },
    );

    let (return_type, finish) = match result_count {
        0 => (
            quote!(Result<(), crate::BuildError>),
            quote! {
                self.append_fixed::<#operand_count, 0>(
                    Opcode::#variant,
                    source,
                    [#(#operands),*],
                    [],
                    #aux_value,
                ).map(|_| ())
            },
        ),
        1 => (
            quote!(Result<crate::ValueId, crate::BuildError>),
            quote! {
                self.append_fixed::<#operand_count, 1>(
                    Opcode::#variant,
                    source,
                    [#(#operands),*],
                    [#(#resolved_result_types),*],
                    #aux_value,
                ).map(|results| results[0])
            },
        ),
        count => {
            let count = syn::Index::from(count);
            (
                quote!(Result<crate::Results<#count>, crate::BuildError>),
                quote! {
                    self.append_fixed::<#operand_count, #count>(
                        Opcode::#variant,
                        source,
                        [#(#operands),*],
                        [#(#resolved_result_types),*],
                        #aux_value,
                    )
                },
            )
        }
    };
    let parameter_count =
        1 + operands.len() + usize::from(result_parameter.is_some()) + usize::from(aux.is_some());
    let grouped = parameter_count > MAX_FLAT_BUILDER_PARAMETERS;
    let operand_type = format_ident!("{variant}Operands");
    let operand_struct = grouped.then(|| {
        let doc = format!("Operands for [`Opcode::{variant}`].");
        quote! {
            #[doc = #doc]
            #[derive(Copy, Clone, Debug, Eq, PartialEq)]
            pub struct #operand_type {
                #(pub #operands: crate::ValueId),*
            }
        }
    });
    let unpack = grouped.then(|| {
        quote! {
            let #operand_type { #(#operands),* } = operands;
        }
    });

    let mut parameters = vec![quote!(source: crate::SourceId)];
    if grouped {
        parameters.push(quote!(operands: #operand_type));
    } else {
        parameters.extend(
            operands
                .iter()
                .map(|operand| quote!(#operand: crate::ValueId)),
        );
    }
    parameters.extend(result_parameter);
    if let Some(aux) = aux {
        let name = aux.name;
        let ty = aux.ty;
        parameters.push(quote!(#name: #ty));
    }

    Ok(BuilderExpansion {
        operand_struct,
        method: quote! {
            #[inline]
            pub fn #method(
                &mut self,
                #(#parameters),*
            ) -> #return_type {
                #unpack
                #finish
            }
        },
    })
}

fn aux(op: &Op) -> Result<Option<Aux>> {
    let mut result = None;
    for attr in op.attrs.iter().filter(|attr| attr.path().is_ident("aux")) {
        if result.is_some() {
            return Err(syn::Error::new_spanned(attr, "duplicate aux property"));
        }
        result = Some(match &attr.meta {
            syn::Meta::Path(_) => Aux {
                name: Ident::new("aux", attr.path().span()),
                ty: syn::parse_quote!(u64),
            },
            syn::Meta::List(_) => attr.parse_args()?,
            syn::Meta::NameValue(_) => {
                return Err(syn::Error::new_spanned(
                    attr,
                    "expected #[aux] or #[aux(name: Type)]",
                ));
            }
        });
    }
    Ok(result)
}

fn to_snake_case(name: &str) -> String {
    let mut output = String::with_capacity(name.len() + 4);
    for (index, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if index != 0 {
                output.push('_');
            }
            output.push(ch.to_ascii_lowercase());
        } else {
            output.push(ch);
        }
    }
    output
}
